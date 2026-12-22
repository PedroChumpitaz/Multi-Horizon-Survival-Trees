#include "solver.h"
#include "leaf_statistics.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace survtree {

namespace {

static constexpr int DEPTH2_BLOCK_SIZE = 256;

static constexpr int DEPTH2_ROOT_BLOCK_SIZE = 64;

static constexpr int DEPTH2_SCAN_BLOCK_SIZE = 64;

#ifndef DEPTH2_AUTO_ROOT_BATCH_CAP
#define DEPTH2_AUTO_ROOT_BATCH_CAP 16
#endif

inline void check_cuda_status(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(what) + ": " + cudaGetErrorString(status));
    }
}

__device__ inline bool rank_goes_left(
    const int* __restrict__ ranks,
    int n,
    int obs,
    int feature,
    int split_pos) {

    return ranks[feature * n + obs] < split_pos;
}

__host__ __device__
inline int depth2_prefix_index(
    int local_root,
    int p,
    int child_feature,
    int side,
    int n,
    int pos) {

    return (((local_root * p + child_feature) * 2 + side) * (n + 1)) + pos;
}

__host__ __device__
inline int ceil_div_int(int a, int b) {
    return (a + b - 1) / b;
}

__device__ inline void reduce_leafagg_pair_block_depth2(
    LeafAgg* s_left,
    LeafAgg* s_right,
    int q) {

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_left[threadIdx.x] =
                add_leaf_aggs(
                    s_left[threadIdx.x],
                    s_left[threadIdx.x + stride],
                    q);

            s_right[threadIdx.x] =
                add_leaf_aggs(
                    s_right[threadIdx.x],
                    s_right[threadIdx.x + stride],
                    q);
        }

        __syncthreads();
    }
}

[[maybe_unused]] __global__ void compute_depth2_root_stats_kernel(
    const double* __restrict__ w,
    const double* __restrict__ wr,
    const double* __restrict__ wnorm2,
    const int* __restrict__ ranks,
    int n,
    int q,
    const int* __restrict__ thresh_feature,
    const int* __restrict__ thresh_split_pos,
    int num_thresholds,
    int min_samples_leaf,
    double min_weight_leaf,
    LeafAgg* __restrict__ root_left,
    LeafAgg* __restrict__ root_right,
    double* __restrict__ root_left_loss,
    double* __restrict__ root_right_loss,
    int* __restrict__ root_valid) {

    const int root_tidx = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ LeafAgg s_left[DEPTH2_ROOT_BLOCK_SIZE];
    __shared__ LeafAgg s_right[DEPTH2_ROOT_BLOCK_SIZE];

    if (root_tidx >= num_thresholds) {
        return;
    }

    const int root_feature = thresh_feature[root_tidx];
    const int root_split_pos = thresh_split_pos[root_tidx];

    LeafAgg local_left = zero_leaf_agg();
    LeafAgg local_right = zero_leaf_agg();

    for (int obs = tid; obs < n; obs += blockDim.x) {
        if (rank_goes_left(
                ranks,
                n,
                obs,
                root_feature,
                root_split_pos)) {

            add_observation_to_leaf_agg(
                &local_left,
                obs,
                q,
                w,
                wr,
                wnorm2);
        } else {
            add_observation_to_leaf_agg(
                &local_right,
                obs,
                q,
                w,
                wr,
                wnorm2);
        }
    }

    s_left[tid] = local_left;
    s_right[tid] = local_right;

    __syncthreads();

    reduce_leafagg_pair_block_depth2(
        s_left,
        s_right,
        q);

    if (tid == 0) {
        const LeafAgg left = s_left[0];
        const LeafAgg right = s_right[0];

        root_left[root_tidx] = left;
        root_right[root_tidx] = right;

        if (!feasible_leaf_agg(left, min_samples_leaf, min_weight_leaf) ||
            !feasible_leaf_agg(right, min_samples_leaf, min_weight_leaf)) {

            root_left_loss[root_tidx] = INFINITY;
            root_right_loss[root_tidx] = INFINITY;
            root_valid[root_tidx] = 0;
            return;
        }

        root_left_loss[root_tidx] = leaf_loss_from_agg(left, q);
        root_right_loss[root_tidx] = leaf_loss_from_agg(right, q);
        root_valid[root_tidx] = 1;
    }
}

[[maybe_unused]] __global__ void build_depth2_prefix_contrib_kernel(
    const double* __restrict__ w,
    const double* __restrict__ wr,
    const double* __restrict__ wnorm2,
    const int* __restrict__ ranks,
    const int* __restrict__ sorted_obs,
    int n,
    int p,
    int q,
    const int* __restrict__ thresh_feature,
    const int* __restrict__ thresh_split_pos,
    int root_start,
    int roots_in_batch,
    int total_prefix_entries,
    int* __restrict__ prefix_keys,
    LeafAgg* __restrict__ prefix_aggs) {

    const int gid =
        static_cast<int>(blockIdx.x) *
            static_cast<int>(blockDim.x) +
        static_cast<int>(threadIdx.x);

    if (gid >= total_prefix_entries) {
        return;
    }

    const int line_len = n + 1;
    const int pos = gid % line_len;

    int tmp = gid / line_len;

    const int side = tmp % 2;
    tmp /= 2;

    const int child_feature = tmp % p;
    const int local_root = tmp / p;

    const int segment_key =
        ((local_root * p + child_feature) * 2 + side);

    if (prefix_keys != nullptr) {
        prefix_keys[gid] = segment_key;
    }

    LeafAgg contrib = zero_leaf_agg();

    if (local_root < roots_in_batch && child_feature < p && pos > 0) {
        const int root_tidx = root_start + local_root;
        const int root_feature = thresh_feature[root_tidx];
        const int root_split_pos = thresh_split_pos[root_tidx];

        const int obs =
            sorted_obs[child_feature * n + (pos - 1)];

        const bool in_root_left =
            rank_goes_left(
                ranks,
                n,
                obs,
                root_feature,
                root_split_pos);

        const bool belongs_to_side =
            side == 0 ? in_root_left : !in_root_left;

        if (belongs_to_side) {
            add_observation_to_leaf_agg(
                &contrib,
                obs,
                q,
                w,
                wr,
                wnorm2);
        }
    }

    prefix_aggs[gid] = contrib;
}

__device__ inline void inclusive_scan_leafagg_block_depth2(
    LeafAgg* s_scan,
    int q) {

    for (int offset = 1; offset < blockDim.x; offset <<= 1) {
        LeafAgg tmp = zero_leaf_agg();

        if (threadIdx.x >= offset) {
            tmp = s_scan[threadIdx.x - offset];
        }

        __syncthreads();

        if (threadIdx.x >= offset) {
            s_scan[threadIdx.x] =
                add_leaf_aggs(
                    tmp,
                    s_scan[threadIdx.x],
                    q);
        }

        __syncthreads();
    }
}

__global__ void segmented_scan_leafagg_lines_kernel_depth2(
    LeafAgg* __restrict__ prefix_aggs,
    int n,
    int p,
    int roots_in_batch,
    int q) {

    const int segment = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    const int total_segments =
        roots_in_batch * p * 2;

    if (segment >= total_segments) {
        return;
    }

    const int line_len = n + 1;
    const int base = segment * line_len;

    __shared__ LeafAgg s_scan[DEPTH2_SCAN_BLOCK_SIZE];
    __shared__ LeafAgg s_carry;

    if (tid == 0) {
        s_carry = zero_leaf_agg();
    }

    __syncthreads();

    for (int tile_start = 0;
         tile_start < line_len;
         tile_start += blockDim.x) {

        const int remaining = line_len - tile_start;
        const int active =
            remaining < blockDim.x ? remaining : blockDim.x;

        const int pos = tile_start + tid;

        LeafAgg val = zero_leaf_agg();

        if (tid < active) {
            val = prefix_aggs[base + pos];
        }

        s_scan[tid] = val;

        __syncthreads();

        inclusive_scan_leafagg_block_depth2(
            s_scan,
            q);

        if (tid < active) {
            const LeafAgg out =
                add_leaf_aggs(
                    s_carry,
                    s_scan[tid],
                    q);

            prefix_aggs[base + pos] = out;
        }

        __syncthreads();

        if (active > 0 && tid == active - 1) {
            s_carry =
                add_leaf_aggs(
                    s_carry,
                    s_scan[tid],
                    q);
        }

        __syncthreads();
    }
}

[[maybe_unused]] __global__ void evaluate_depth2_child_feature_prefix_kernel(
    const int* __restrict__ thresh_split_pos,
    const int* __restrict__ threshold_offsets,
    int n,
    int p,
    int q,
    int root_start,
    int roots_in_batch,
    double lambda_eff,
    int min_samples_leaf,
    double min_weight_leaf,
    const LeafAgg* __restrict__ root_left,
    const LeafAgg* __restrict__ root_right,
    const int* __restrict__ root_valid,
    const LeafAgg* __restrict__ prefix_aggs,
    double* __restrict__ out_left_obj,
    double* __restrict__ out_left_sse,
    int* __restrict__ out_left_tidx,
    double* __restrict__ out_right_obj,
    double* __restrict__ out_right_sse,
    int* __restrict__ out_right_tidx) {

    const int job = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    const int local_root = job / p;
    const int child_feature = job - local_root * p;

    if (local_root >= roots_in_batch || child_feature >= p) {
        return;
    }

    const int root_tidx = root_start + local_root;

    const std::size_t out_idx =
        static_cast<std::size_t>(root_tidx) *
            static_cast<std::size_t>(p) +
        static_cast<std::size_t>(child_feature);

    __shared__ double s_left_obj[DEPTH2_BLOCK_SIZE];
    __shared__ double s_left_sse[DEPTH2_BLOCK_SIZE];
    __shared__ int s_left_tidx[DEPTH2_BLOCK_SIZE];

    __shared__ double s_right_obj[DEPTH2_BLOCK_SIZE];
    __shared__ double s_right_sse[DEPTH2_BLOCK_SIZE];
    __shared__ int s_right_tidx[DEPTH2_BLOCK_SIZE];

    double best_left_obj = INFINITY;
    double best_left_sse = INFINITY;
    int best_left_tidx = -1;

    double best_right_obj = INFINITY;
    double best_right_sse = INFINITY;
    int best_right_tidx = -1;

    if (root_valid[root_tidx] != 0) {
        const int child_begin = threshold_offsets[child_feature];
        const int child_end = threshold_offsets[child_feature + 1];

        const LeafAgg root_l = root_left[root_tidx];
        const LeafAgg root_r = root_right[root_tidx];

        for (int child_tidx = child_begin + tid;
             child_tidx < child_end;
             child_tidx += blockDim.x) {

            const int split_pos = thresh_split_pos[child_tidx];

            const int ll_idx =
                depth2_prefix_index(
                    local_root,
                    p,
                    child_feature,
                    0,
                    n,
                    split_pos);

            const int rl_idx =
                depth2_prefix_index(
                    local_root,
                    p,
                    child_feature,
                    1,
                    n,
                    split_pos);

            const LeafAgg ll = prefix_aggs[ll_idx];
            const LeafAgg rl = prefix_aggs[rl_idx];

            const LeafAgg lr =
                sub_leaf_aggs(
                    root_l,
                    ll,
                    q);

            const LeafAgg rr =
                sub_leaf_aggs(
                    root_r,
                    rl,
                    q);

            if (feasible_leaf_agg(ll, min_samples_leaf, min_weight_leaf) &&
                feasible_leaf_agg(lr, min_samples_leaf, min_weight_leaf)) {

                const double sse =
                    leaf_loss_from_agg(ll, q) +
                    leaf_loss_from_agg(lr, q);

                const double obj = sse + lambda_eff;

                if (obj < best_left_obj) {
                    best_left_obj = obj;
                    best_left_sse = sse;
                    best_left_tidx = child_tidx;
                }
            }

            if (feasible_leaf_agg(rl, min_samples_leaf, min_weight_leaf) &&
                feasible_leaf_agg(rr, min_samples_leaf, min_weight_leaf)) {

                const double sse =
                    leaf_loss_from_agg(rl, q) +
                    leaf_loss_from_agg(rr, q);

                const double obj = sse + lambda_eff;

                if (obj < best_right_obj) {
                    best_right_obj = obj;
                    best_right_sse = sse;
                    best_right_tidx = child_tidx;
                }
            }
        }
    }

    s_left_obj[tid] = best_left_obj;
    s_left_sse[tid] = best_left_sse;
    s_left_tidx[tid] = best_left_tidx;

    s_right_obj[tid] = best_right_obj;
    s_right_sse[tid] = best_right_sse;
    s_right_tidx[tid] = best_right_tidx;

    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const int other = tid + stride;

            if (s_left_obj[other] < s_left_obj[tid]) {
                s_left_obj[tid] = s_left_obj[other];
                s_left_sse[tid] = s_left_sse[other];
                s_left_tidx[tid] = s_left_tidx[other];
            }

            if (s_right_obj[other] < s_right_obj[tid]) {
                s_right_obj[tid] = s_right_obj[other];
                s_right_sse[tid] = s_right_sse[other];
                s_right_tidx[tid] = s_right_tidx[other];
            }
        }

        __syncthreads();
    }

    if (tid == 0) {
        out_left_obj[out_idx] = s_left_obj[0];
        out_left_sse[out_idx] = s_left_sse[0];
        out_left_tidx[out_idx] = s_left_tidx[0];

        out_right_obj[out_idx] = s_right_obj[0];
        out_right_sse[out_idx] = s_right_sse[0];
        out_right_tidx[out_idx] = s_right_tidx[0];
    }
}

__global__ void compute_depth2_root_stats_selected_kernel(
    const double* __restrict__ w,
    const double* __restrict__ wr,
    const double* __restrict__ wnorm2,
    const int* __restrict__ ranks,
    int n,
    int q,
    const int* __restrict__ thresh_feature,
    const int* __restrict__ thresh_split_pos,
    const int* __restrict__ selected_root_tidx,
    int selected_count,
    int min_samples_leaf,
    double min_weight_leaf,
    LeafAgg* __restrict__ root_left,
    LeafAgg* __restrict__ root_right,
    double* __restrict__ root_left_loss,
    double* __restrict__ root_right_loss,
    int* __restrict__ root_valid) {

    const int local_root = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ LeafAgg s_left[DEPTH2_ROOT_BLOCK_SIZE];
    __shared__ LeafAgg s_right[DEPTH2_ROOT_BLOCK_SIZE];

    if (local_root >= selected_count) {
        return;
    }

    const int root_tidx = selected_root_tidx[local_root];
    const int root_feature = thresh_feature[root_tidx];
    const int root_split_pos = thresh_split_pos[root_tidx];

    LeafAgg local_left = zero_leaf_agg();
    LeafAgg local_right = zero_leaf_agg();

    for (int obs = tid; obs < n; obs += blockDim.x) {
        if (rank_goes_left(
                ranks,
                n,
                obs,
                root_feature,
                root_split_pos)) {

            add_observation_to_leaf_agg(
                &local_left,
                obs,
                q,
                w,
                wr,
                wnorm2);
        } else {
            add_observation_to_leaf_agg(
                &local_right,
                obs,
                q,
                w,
                wr,
                wnorm2);
        }
    }

    s_left[tid] = local_left;
    s_right[tid] = local_right;

    __syncthreads();

    reduce_leafagg_pair_block_depth2(
        s_left,
        s_right,
        q);

    if (tid == 0) {
        const LeafAgg left = s_left[0];
        const LeafAgg right = s_right[0];

        root_left[local_root] = left;
        root_right[local_root] = right;

        if (!feasible_leaf_agg(left, min_samples_leaf, min_weight_leaf) ||
            !feasible_leaf_agg(right, min_samples_leaf, min_weight_leaf)) {

            root_left_loss[local_root] = INFINITY;
            root_right_loss[local_root] = INFINITY;
            root_valid[local_root] = 0;
            return;
        }

        root_left_loss[local_root] = leaf_loss_from_agg(left, q);
        root_right_loss[local_root] = leaf_loss_from_agg(right, q);
        root_valid[local_root] = 1;
    }
}

__global__ void build_depth2_prefix_contrib_selected_kernel(
    const double* __restrict__ w,
    const double* __restrict__ wr,
    const double* __restrict__ wnorm2,
    const int* __restrict__ ranks,
    const int* __restrict__ sorted_obs,
    int n,
    int p,
    int q,
    const int* __restrict__ thresh_feature,
    const int* __restrict__ thresh_split_pos,
    const int* __restrict__ selected_root_tidx,
    int selected_count,
    int total_prefix_entries,
    LeafAgg* __restrict__ prefix_aggs) {

    const int gid =
        static_cast<int>(blockIdx.x) *
            static_cast<int>(blockDim.x) +
        static_cast<int>(threadIdx.x);

    if (gid >= total_prefix_entries) {
        return;
    }

    const int line_len = n + 1;
    const int pos = gid % line_len;

    int tmp = gid / line_len;

    const int side = tmp % 2;
    tmp /= 2;

    const int child_feature = tmp % p;
    const int local_root = tmp / p;

    LeafAgg contrib = zero_leaf_agg();

    if (local_root < selected_count && child_feature < p && pos > 0) {
        const int root_tidx = selected_root_tidx[local_root];
        const int root_feature = thresh_feature[root_tidx];
        const int root_split_pos = thresh_split_pos[root_tidx];

        const int obs =
            sorted_obs[child_feature * n + (pos - 1)];

        const bool in_root_left =
            rank_goes_left(
                ranks,
                n,
                obs,
                root_feature,
                root_split_pos);

        const bool belongs_to_side =
            side == 0 ? in_root_left : !in_root_left;

        if (belongs_to_side) {
            add_observation_to_leaf_agg(
                &contrib,
                obs,
                q,
                w,
                wr,
                wnorm2);
        }
    }

    prefix_aggs[gid] = contrib;
}

__global__ void evaluate_depth2_child_feature_prefix_selected_kernel(
    const int* __restrict__ thresh_split_pos,
    const int* __restrict__ threshold_offsets,
    const int* __restrict__ selected_root_tidx,
    int selected_count,
    int n,
    int p,
    int q,
    double lambda_eff,
    int min_samples_leaf,
    double min_weight_leaf,
    const LeafAgg* __restrict__ root_left,
    const LeafAgg* __restrict__ root_right,
    const int* __restrict__ root_valid,
    const LeafAgg* __restrict__ prefix_aggs,
    double* __restrict__ out_left_obj,
    double* __restrict__ out_left_sse,
    int* __restrict__ out_left_tidx,
    double* __restrict__ out_right_obj,
    double* __restrict__ out_right_sse,
    int* __restrict__ out_right_tidx,
    double* __restrict__ out_left_relaxed_obj,
    double* __restrict__ out_right_relaxed_obj) {

    const int job = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    const int local_root = job / p;
    const int child_feature = job - local_root * p;

    if (local_root >= selected_count || child_feature >= p) {
        return;
    }

    (void)selected_root_tidx;

    const std::size_t out_idx =
        static_cast<std::size_t>(local_root) *
            static_cast<std::size_t>(p) +
        static_cast<std::size_t>(child_feature);

    __shared__ double s_left_obj[DEPTH2_BLOCK_SIZE];
    __shared__ double s_left_sse[DEPTH2_BLOCK_SIZE];
    __shared__ int s_left_tidx[DEPTH2_BLOCK_SIZE];

    __shared__ double s_right_obj[DEPTH2_BLOCK_SIZE];
    __shared__ double s_right_sse[DEPTH2_BLOCK_SIZE];
    __shared__ int s_right_tidx[DEPTH2_BLOCK_SIZE];

    __shared__ double s_left_relaxed_obj[DEPTH2_BLOCK_SIZE];
    __shared__ double s_right_relaxed_obj[DEPTH2_BLOCK_SIZE];

    double best_left_obj = INFINITY;
    double best_left_sse = INFINITY;
    int best_left_tidx = -1;

    double best_right_obj = INFINITY;
    double best_right_sse = INFINITY;
    int best_right_tidx = -1;

    double best_left_relaxed_obj = INFINITY;
    double best_right_relaxed_obj = INFINITY;

    if (root_valid[local_root] != 0) {
        const int child_begin = threshold_offsets[child_feature];
        const int child_end = threshold_offsets[child_feature + 1];

        const LeafAgg root_l = root_left[local_root];
        const LeafAgg root_r = root_right[local_root];

        best_left_relaxed_obj = leaf_loss_from_agg(root_l, q);
        best_right_relaxed_obj = leaf_loss_from_agg(root_r, q);

        for (int child_tidx = child_begin + tid;
             child_tidx < child_end;
             child_tidx += blockDim.x) {

            const int split_pos = thresh_split_pos[child_tidx];

            const int ll_idx =
                depth2_prefix_index(
                    local_root,
                    p,
                    child_feature,
                    0,
                    n,
                    split_pos);

            const int rl_idx =
                depth2_prefix_index(
                    local_root,
                    p,
                    child_feature,
                    1,
                    n,
                    split_pos);

            const LeafAgg ll = prefix_aggs[ll_idx];
            const LeafAgg rl = prefix_aggs[rl_idx];

            const LeafAgg lr =
                sub_leaf_aggs(
                    root_l,
                    ll,
                    q);

            const LeafAgg rr =
                sub_leaf_aggs(
                    root_r,
                    rl,
                    q);

            if (feasible_leaf_agg(ll, 1) &&
                feasible_leaf_agg(lr, 1)) {

                const double relaxed_sse =
                    leaf_loss_from_agg(ll, q) +
                    leaf_loss_from_agg(lr, q);

                const double relaxed_obj = relaxed_sse + lambda_eff;

                if (relaxed_obj < best_left_relaxed_obj) {
                    best_left_relaxed_obj = relaxed_obj;
                }
            }

            if (feasible_leaf_agg(rl, 1) &&
                feasible_leaf_agg(rr, 1)) {

                const double relaxed_sse =
                    leaf_loss_from_agg(rl, q) +
                    leaf_loss_from_agg(rr, q);

                const double relaxed_obj = relaxed_sse + lambda_eff;

                if (relaxed_obj < best_right_relaxed_obj) {
                    best_right_relaxed_obj = relaxed_obj;
                }
            }

            if (feasible_leaf_agg(ll, min_samples_leaf, min_weight_leaf) &&
                feasible_leaf_agg(lr, min_samples_leaf, min_weight_leaf)) {

                const double sse =
                    leaf_loss_from_agg(ll, q) +
                    leaf_loss_from_agg(lr, q);

                const double obj = sse + lambda_eff;

                if (obj < best_left_obj) {
                    best_left_obj = obj;
                    best_left_sse = sse;
                    best_left_tidx = child_tidx;
                }
            }

            if (feasible_leaf_agg(rl, min_samples_leaf, min_weight_leaf) &&
                feasible_leaf_agg(rr, min_samples_leaf, min_weight_leaf)) {

                const double sse =
                    leaf_loss_from_agg(rl, q) +
                    leaf_loss_from_agg(rr, q);

                const double obj = sse + lambda_eff;

                if (obj < best_right_obj) {
                    best_right_obj = obj;
                    best_right_sse = sse;
                    best_right_tidx = child_tidx;
                }
            }
        }
    }

    s_left_obj[tid] = best_left_obj;
    s_left_sse[tid] = best_left_sse;
    s_left_tidx[tid] = best_left_tidx;

    s_right_obj[tid] = best_right_obj;
    s_right_sse[tid] = best_right_sse;
    s_right_tidx[tid] = best_right_tidx;

    s_left_relaxed_obj[tid] = best_left_relaxed_obj;
    s_right_relaxed_obj[tid] = best_right_relaxed_obj;

    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const int other = tid + stride;

            if (s_left_obj[other] < s_left_obj[tid]) {
                s_left_obj[tid] = s_left_obj[other];
                s_left_sse[tid] = s_left_sse[other];
                s_left_tidx[tid] = s_left_tidx[other];
            }

            if (s_right_obj[other] < s_right_obj[tid]) {
                s_right_obj[tid] = s_right_obj[other];
                s_right_sse[tid] = s_right_sse[other];
                s_right_tidx[tid] = s_right_tidx[other];
            }

            if (s_left_relaxed_obj[other] < s_left_relaxed_obj[tid]) {
                s_left_relaxed_obj[tid] = s_left_relaxed_obj[other];
            }

            if (s_right_relaxed_obj[other] < s_right_relaxed_obj[tid]) {
                s_right_relaxed_obj[tid] = s_right_relaxed_obj[other];
            }
        }

        __syncthreads();
    }

    if (tid == 0) {
        out_left_obj[out_idx] = s_left_obj[0];
        out_left_sse[out_idx] = s_left_sse[0];
        out_left_tidx[out_idx] = s_left_tidx[0];

        out_right_obj[out_idx] = s_right_obj[0];
        out_right_sse[out_idx] = s_right_sse[0];
        out_right_tidx[out_idx] = s_right_tidx[0];

        out_left_relaxed_obj[out_idx] = s_left_relaxed_obj[0];
        out_right_relaxed_obj[out_idx] = s_right_relaxed_obj[0];
    }
}

Dataset ensure_spectral_dataset(const Dataset& input) {
    Dataset out = input;

    if (out.n <= 0 || out.p <= 0) {
        throw std::invalid_argument("Need n > 0 and p > 0.");
    }

    if (out.q <= 0) {
        out.q = 1;
    }

    const int original_n = out.n;

    out.original_n = original_n;
    out.n_positive_weight = 0;
    out.n_zero_weight_dropped = 0;
    out.weight_sum = 0.0;
    out.weight_max = 0.0;

    if (!out.y.empty() && static_cast<int>(out.y.size()) != original_n) {
        throw std::invalid_argument("Dataset.y has inconsistent size.");
    }

    if (out.r.empty()) {
        if (out.y.empty()) {
            throw std::invalid_argument(
                "Dataset must contain either weighted responses r or legacy target y.");
        }

        out.q = 1;
        out.r.assign(out.y.begin(), out.y.end());
        out.legacy_scalar_target = true;
    }

    if (out.q <= 0 || out.q > MAX_Q) {
        throw std::invalid_argument(
            "Response dimension q must satisfy 1 <= q <= MAX_Q.");
    }

    if (static_cast<int>(out.x.size()) != original_n * out.p) {
        throw std::invalid_argument("Dataset.x has inconsistent size.");
    }

    if (static_cast<int>(out.r.size()) != original_n * out.q) {
        throw std::invalid_argument("Dataset.r has inconsistent size.");
    }

    if (out.w.empty()) {
        out.w.assign(static_cast<std::size_t>(original_n), 1.0);
    }

    if (static_cast<int>(out.w.size()) != original_n) {
        throw std::invalid_argument("Dataset.w has inconsistent size.");
    }

    std::vector<int> keep_rows;
    keep_rows.reserve(static_cast<std::size_t>(original_n));

    for (int i = 0; i < original_n; ++i) {
        const double wi = out.w[static_cast<std::size_t>(i)];

        if (!std::isfinite(wi) || wi < 0.0) {
            throw std::invalid_argument(
                "All weights must be finite and nonnegative; zero weights are dropped.");
        }

        if (wi > 0.0) {
            keep_rows.push_back(i);
            out.weight_sum += wi;
            out.weight_max = std::max(out.weight_max, wi);
        }
    }

    out.n_positive_weight = static_cast<int>(keep_rows.size());
    out.n_zero_weight_dropped = original_n - out.n_positive_weight;

    if (keep_rows.empty()) {
        throw std::invalid_argument(
            "At least one observation must have positive weight.");
    }

    if (static_cast<int>(keep_rows.size()) != original_n) {
        const int kept_n = static_cast<int>(keep_rows.size());

        std::vector<double> compact_x(
            static_cast<std::size_t>(kept_n) *
            static_cast<std::size_t>(out.p));

        std::vector<double> compact_r(
            static_cast<std::size_t>(kept_n) *
            static_cast<std::size_t>(out.q));

        std::vector<double> compact_w(
            static_cast<std::size_t>(kept_n));

        std::vector<double> compact_y;
        if (!out.y.empty()) {
            compact_y.resize(static_cast<std::size_t>(kept_n));
        }

        for (int new_i = 0; new_i < kept_n; ++new_i) {
            const int old_i = keep_rows[static_cast<std::size_t>(new_i)];

            for (int f = 0; f < out.p; ++f) {
                compact_x[static_cast<std::size_t>(new_i * out.p + f)] =
                    out.x[static_cast<std::size_t>(old_i * out.p + f)];
            }

            for (int a = 0; a < out.q; ++a) {
                compact_r[static_cast<std::size_t>(new_i * out.q + a)] =
                    out.r[static_cast<std::size_t>(old_i * out.q + a)];
            }

            compact_w[static_cast<std::size_t>(new_i)] =
                out.w[static_cast<std::size_t>(old_i)];

            if (!compact_y.empty()) {
                compact_y[static_cast<std::size_t>(new_i)] =
                    out.y[static_cast<std::size_t>(old_i)];
            }
        }

        out.n = kept_n;
        out.x = std::move(compact_x);
        out.r = std::move(compact_r);
        out.w = std::move(compact_w);

        if (!out.y.empty()) {
            out.y = std::move(compact_y);
        }
    }

    out.wr.assign(
        static_cast<std::size_t>(out.n * out.q),
        0.0);

    out.wnorm2.assign(
        static_cast<std::size_t>(out.n),
        0.0);

    for (int i = 0; i < out.n; ++i) {
        const double wi = out.w[static_cast<std::size_t>(i)];

        if (!(wi > 0.0) || !std::isfinite(wi)) {
            throw std::invalid_argument(
                "Internal error: compacted dataset contains a nonpositive weight.");
        }

        double norm2 = 0.0;

        for (int a = 0; a < out.q; ++a) {
            const std::size_t idx =
                static_cast<std::size_t>(i * out.q + a);

            const double ria = out.r[idx];

            if (!std::isfinite(ria)) {
                throw std::invalid_argument(
                    "All positive-weight response entries must be finite.");
            }

            out.wr[idx] = wi * ria;
            norm2 += ria * ria;
        }

        out.wnorm2[static_cast<std::size_t>(i)] = wi * norm2;
    }

    for (double v : out.x) {
        if (!std::isfinite(v)) {
            throw std::invalid_argument(
                "All positive-weight feature entries must be finite.");
        }
    }

    return out;
}

Dataset ensure_survival_curve_dataset(const Dataset& input) {
    Dataset out = input;

    if (out.n <= 0 || out.p <= 0) {
        throw std::invalid_argument("Need n > 0 and p > 0.");
    }

    const int K = out.num_horizons;
    const int original_n = out.n;

    if (K <= 0 || K > MAX_Q) {
        throw std::invalid_argument(
            "Multi-horizon survival requires 1 <= K <= MAX_Q.");
    }

    if (static_cast<int>(out.x.size()) != original_n * out.p) {
        throw std::invalid_argument("Dataset.x has inconsistent size.");
    }

    if (static_cast<int>(out.survival_z.size()) != original_n * K) {
        throw std::invalid_argument(
            "Dataset.survival_z has inconsistent size.");
    }

    if (out.survival_w.empty()) {
        out.survival_w.assign(
            static_cast<std::size_t>(original_n * K),
            1.0);
    }

    if (static_cast<int>(out.survival_w.size()) != original_n * K) {
        throw std::invalid_argument(
            "Dataset.survival_w has inconsistent size.");
    }

    if (out.time_weights.empty()) {
        out.time_weights.assign(static_cast<std::size_t>(K), 1.0);
    }

    if (static_cast<int>(out.time_weights.size()) != K) {
        throw std::invalid_argument(
            "Dataset.time_weights has inconsistent size.");
    }

    for (double alpha : out.time_weights) {
        if (!std::isfinite(alpha) || !(alpha > 0.0)) {
            throw std::invalid_argument(
                "All time weights must be finite and strictly positive.");
        }
    }

    if (!out.time_grid.empty()) {
        if (static_cast<int>(out.time_grid.size()) != K) {
            throw std::invalid_argument(
                "Dataset.time_grid has inconsistent size.");
        }

        for (int k = 0; k < K; ++k) {
            const double tau = out.time_grid[static_cast<std::size_t>(k)];

            if (!std::isfinite(tau) ||
                (k > 0 &&
                 !(out.time_grid[static_cast<std::size_t>(k - 1)] < tau))) {
                throw std::invalid_argument(
                    "The survival time grid must be finite and strictly increasing.");
            }
        }
    }

    out.original_n = original_n;
    out.n_positive_weight = 0;
    out.n_zero_weight_dropped = 0;
    out.weight_sum = 0.0;
    out.weight_max = 0.0;
    out.q = K;
    out.legacy_scalar_target = false;

    std::vector<int> keep_rows;
    keep_rows.reserve(static_cast<std::size_t>(original_n));

    for (int i = 0; i < original_n; ++i) {
        bool any_positive = false;

        for (int f = 0; f < out.p; ++f) {
            const double xif =
                out.x[static_cast<std::size_t>(i * out.p + f)];

            if (!std::isfinite(xif)) {
                throw std::invalid_argument(
                    "All multi-horizon feature entries must be finite.");
            }
        }

        for (int k = 0; k < K; ++k) {
            const std::size_t idx =
                static_cast<std::size_t>(i * K + k);

            const double wik = out.survival_w[idx];
            double zik = out.survival_z[idx];

            if (!std::isfinite(wik) || wik < 0.0) {
                throw std::invalid_argument(
                    "All horizon-specific weights must be finite and nonnegative.");
            }

            if (wik == 0.0 && !std::isfinite(zik)) {
                out.survival_z[idx] = 0.0;
                zik = 0.0;
            }

            if (!std::isfinite(zik) || zik < 0.0 || zik > 1.0) {
                throw std::invalid_argument(
                    "All positive-weight survival responses must lie in [0,1].");
            }

            if (wik > 0.0) {
                any_positive = true;
                out.weight_sum += wik;
                out.weight_max = std::max(out.weight_max, wik);
            }
        }

        for (int k = 0; k + 1 < K; ++k) {
            const std::size_t a = static_cast<std::size_t>(i * K + k);
            const std::size_t b = a + 1;

            if (out.survival_w[a] > 0.0 &&
                out.survival_w[b] > 0.0 &&
                out.survival_z[a] + 1e-12 < out.survival_z[b]) {
                throw std::invalid_argument(
                    "Observed survival responses must be nonincreasing "
                    "where adjacent horizon weights are positive.");
            }
        }

        if (any_positive) {
            keep_rows.push_back(i);
        }
    }

    out.n_positive_weight = static_cast<int>(keep_rows.size());
    out.n_zero_weight_dropped = original_n - out.n_positive_weight;

    if (keep_rows.empty()) {
        throw std::invalid_argument(
            "At least one row must have positive weight at some horizon.");
    }

    if (static_cast<int>(keep_rows.size()) != original_n) {
        const int kept_n = static_cast<int>(keep_rows.size());

        std::vector<double> compact_x(
            static_cast<std::size_t>(kept_n * out.p));
        std::vector<double> compact_z(
            static_cast<std::size_t>(kept_n * K));
        std::vector<double> compact_w(
            static_cast<std::size_t>(kept_n * K));
        std::vector<double> compact_y;

        if (!out.y.empty()) {
            compact_y.resize(static_cast<std::size_t>(kept_n));
        }

        for (int new_i = 0; new_i < kept_n; ++new_i) {
            const int old_i = keep_rows[static_cast<std::size_t>(new_i)];

            for (int f = 0; f < out.p; ++f) {
                compact_x[static_cast<std::size_t>(new_i * out.p + f)] =
                    out.x[static_cast<std::size_t>(old_i * out.p + f)];
            }

            for (int k = 0; k < K; ++k) {
                compact_z[static_cast<std::size_t>(new_i * K + k)] =
                    out.survival_z[static_cast<std::size_t>(old_i * K + k)];
                compact_w[static_cast<std::size_t>(new_i * K + k)] =
                    out.survival_w[static_cast<std::size_t>(old_i * K + k)];
            }

            if (!compact_y.empty()) {
                compact_y[static_cast<std::size_t>(new_i)] =
                    out.y[static_cast<std::size_t>(old_i)];
            }
        }

        out.n = kept_n;
        out.x = std::move(compact_x);
        out.survival_z = std::move(compact_z);
        out.survival_w = std::move(compact_w);

        if (!out.y.empty()) {
            out.y = std::move(compact_y);
        }
    }

    out.r.clear();
    out.w.clear();
    out.wr.clear();
    out.wnorm2.clear();
    return out;
}

bool is_survival_curve_objective(ObjectiveMode mode) {
    return mode == ObjectiveMode::SurvivalMultiHorizonUnconstrained ||
           mode == ObjectiveMode::SurvivalMultiHorizonMonotone;
}

struct Split {
    int feature = -1;
    double threshold = std::numeric_limits<double>::quiet_NaN();

    bool valid() const {
        return feature >= 0 && std::isfinite(threshold);
    }
};

struct RankThresholdGrid {
    std::vector<std::vector<double>> thresholds_by_feature;

    std::vector<int> threshold_feature;
    std::vector<double> threshold_value;
    std::vector<int> threshold_split_pos;

    std::vector<int> threshold_offsets;

    std::vector<int> sorted_obs;
    std::vector<int> ranks;
};

int candidate_threshold_cap_from_options(
    const SolverOptions& options) {

    if (options.mode == SolveMode::Exact) {
        return 0;
    }

    const char* env =
        std::getenv("OST_MAX_THRESHOLDS_PER_FEATURE");

    if (env == nullptr || *env == '\0') {
        return 2048;
    }

    char* end_ptr = nullptr;
    const long parsed = std::strtol(env, &end_ptr, 10);

    if (end_ptr == env || parsed <= 0) {
        throw std::invalid_argument(
            "OST_MAX_THRESHOLDS_PER_FEATURE must be a positive integer.");
    }

    if (parsed > static_cast<long>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            "OST_MAX_THRESHOLDS_PER_FEATURE is too large.");
    }

    return static_cast<int>(parsed);
}

RankThresholdGrid build_rank_threshold_grid(
    const Dataset& dataset,
    int min_samples_leaf,
    int max_thresholds_per_feature) {

    RankThresholdGrid grid;

    grid.thresholds_by_feature.resize(
        static_cast<std::size_t>(dataset.p));

    grid.threshold_offsets.assign(
        static_cast<std::size_t>(dataset.p + 1),
        0);

    grid.sorted_obs.assign(
        static_cast<std::size_t>(dataset.p) *
            static_cast<std::size_t>(dataset.n),
        0);

    grid.ranks.assign(
        static_cast<std::size_t>(dataset.p) *
            static_cast<std::size_t>(dataset.n),
        0);

    for (int f = 0; f < dataset.p; ++f) {
        grid.threshold_offsets[static_cast<std::size_t>(f)] =
            static_cast<int>(grid.threshold_feature.size());

        std::vector<std::pair<double, int>> vals;
        vals.reserve(static_cast<std::size_t>(dataset.n));

        for (int i = 0; i < dataset.n; ++i) {
            vals.emplace_back(
                dataset.x[static_cast<std::size_t>(
                    i * dataset.p + f)],
                i);
        }

        std::stable_sort(
            vals.begin(),
            vals.end(),
            [](const std::pair<double, int>& a,
               const std::pair<double, int>& b) {
                if (a.first < b.first) {
                    return true;
                }
                if (b.first < a.first) {
                    return false;
                }
                return a.second < b.second;
            });

        for (int pos = 0; pos < dataset.n; ++pos) {
            const int obs =
                vals[static_cast<std::size_t>(pos)].second;

            grid.sorted_obs[static_cast<std::size_t>(
                f * dataset.n + pos)] = obs;

            grid.ranks[static_cast<std::size_t>(
                f * dataset.n + obs)] = pos;
        }

        std::vector<int> valid_split_positions;
        valid_split_positions.reserve(
            static_cast<std::size_t>(dataset.n));

        for (int pos = 0; pos + 1 < dataset.n; ++pos) {
            const double a =
                vals[static_cast<std::size_t>(pos)].first;

            const double b =
                vals[static_cast<std::size_t>(pos + 1)].first;

            if (!(a < b)) {
                continue;
            }

            const int split_pos = pos + 1;
            const int left_count = split_pos;
            const int right_count = dataset.n - split_pos;

            if (left_count < min_samples_leaf ||
                right_count < min_samples_leaf) {
                continue;
            }

            valid_split_positions.push_back(split_pos);
        }

        std::vector<double>& grid_f =
            grid.thresholds_by_feature[static_cast<std::size_t>(f)];

        auto emit_split = [&](int split_pos) {
            const int pos = split_pos - 1;

            const double a =
                vals[static_cast<std::size_t>(pos)].first;

            const double b =
                vals[static_cast<std::size_t>(pos + 1)].first;

            const double threshold = 0.5 * (a + b);

            grid_f.push_back(threshold);
            grid.threshold_feature.push_back(f);
            grid.threshold_value.push_back(threshold);
            grid.threshold_split_pos.push_back(split_pos);
        };

        const int valid_count =
            static_cast<int>(valid_split_positions.size());

        if (valid_count == 0) {
            grid.threshold_offsets[static_cast<std::size_t>(f + 1)] =
                static_cast<int>(grid.threshold_feature.size());
            continue;
        }

        if (max_thresholds_per_feature <= 0 ||
            valid_count <= max_thresholds_per_feature) {

            for (int split_pos : valid_split_positions) {
                emit_split(split_pos);
            }
        } else if (max_thresholds_per_feature == 1) {
            emit_split(
                valid_split_positions[
                    static_cast<std::size_t>(valid_count / 2)]);
        } else {
            const int cap = max_thresholds_per_feature;

            for (int k = 0; k < cap; ++k) {
                const long long numerator =
                    static_cast<long long>(k) *
                    static_cast<long long>(valid_count - 1);

                const int chosen_idx =
                    static_cast<int>(
                        numerator /
                        static_cast<long long>(cap - 1));

                emit_split(
                    valid_split_positions[
                        static_cast<std::size_t>(chosen_idx)]);
            }
        }

        grid.threshold_offsets[static_cast<std::size_t>(f + 1)] =
            static_cast<int>(grid.threshold_feature.size());
    }

    return grid;
}

LeafAgg compute_stats_for_rows(
    const Dataset& dataset,
    const std::vector<int>& rows) {

    LeafAgg agg = zero_leaf_agg();

    for (int obs : rows) {
        add_observation_to_leaf_agg(
            &agg,
            obs,
            dataset.q,
            dataset.w.data(),
            dataset.wr.data(),
            dataset.wnorm2.data());
    }

    return agg;
}

LeafAgg compute_stats_all(const Dataset& dataset) {
    LeafAgg agg = zero_leaf_agg();

    for (int obs = 0; obs < dataset.n; ++obs) {
        add_observation_to_leaf_agg(
            &agg,
            obs,
            dataset.q,
            dataset.w.data(),
            dataset.wr.data(),
            dataset.wnorm2.data());
    }

    return agg;
}

bool split_has_valid_feature(
    const Dataset& dataset,
    const Split& split) {

    return split.feature >= 0 &&
           split.feature < dataset.p &&
           std::isfinite(split.threshold);
}

bool row_goes_left(
    const Dataset& dataset,
    int row,
    const Split& split) {

    return dataset.x[static_cast<std::size_t>(
               row * dataset.p + split.feature)] <= split.threshold;
}

void split_rows(
    const Dataset& dataset,
    const std::vector<int>& rows,
    const Split& split,
    std::vector<int>* left,
    std::vector<int>* right) {

    left->clear();
    right->clear();

    if (!split.valid()) {
        *left = rows;
        return;
    }

    for (int row : rows) {
        if (row_goes_left(dataset, row, split)) {
            left->push_back(row);
        } else {
            right->push_back(row);
        }
    }
}

bool feasible_rows(
    const Dataset& dataset,
    const std::vector<int>& left,
    const std::vector<int>& right,
    int min_samples_leaf,
    double min_weight_leaf) {

    if (static_cast<int>(left.size()) < min_samples_leaf ||
        static_cast<int>(right.size()) < min_samples_leaf) {
        return false;
    }

    const LeafAgg left_stats = compute_stats_for_rows(dataset, left);
    const LeafAgg right_stats = compute_stats_for_rows(dataset, right);

    return feasible_leaf_agg(left_stats, min_samples_leaf, min_weight_leaf) &&
           feasible_leaf_agg(right_stats, min_samples_leaf, min_weight_leaf);
}

SurvivalCurveAgg compute_survival_stats_for_rows(
    const Dataset& dataset,
    const std::vector<int>& rows) {

    SurvivalCurveAgg agg = zero_survival_curve_agg();

    for (int obs : rows) {
        add_survival_observation_to_agg(
            &agg,
            obs,
            dataset.num_horizons,
            dataset.survival_z.data(),
            dataset.survival_w.data());
    }

    return agg;
}

SurvivalCurveAgg compute_survival_stats_all(const Dataset& dataset) {
    SurvivalCurveAgg agg = zero_survival_curve_agg();

    for (int obs = 0; obs < dataset.n; ++obs) {
        add_survival_observation_to_agg(
            &agg,
            obs,
            dataset.num_horizons,
            dataset.survival_z.data(),
            dataset.survival_w.data());
    }

    return agg;
}

double survival_leaf_loss_for_mode(
    const Dataset& dataset,
    const SurvivalCurveAgg& agg,
    ObjectiveMode mode) {

    if (mode == ObjectiveMode::SurvivalMultiHorizonUnconstrained) {
        return survival_unconstrained_leaf_loss(
            agg,
            dataset.num_horizons,
            dataset.time_weights.data());
    }

    if (mode == ObjectiveMode::SurvivalMultiHorizonMonotone) {
        return survival_monotone_leaf_loss_pava(
            agg,
            dataset.num_horizons,
            dataset.time_weights.data());
    }

    throw std::invalid_argument(
        "survival_leaf_loss_for_mode received a non-survival objective.");
}

double survival_leaf_curve_for_mode(
    const Dataset& dataset,
    const SurvivalCurveAgg& agg,
    ObjectiveMode mode,
    double* fitted) {

    if (mode == ObjectiveMode::SurvivalMultiHorizonUnconstrained) {
        return survival_unconstrained_leaf_curve(
            agg,
            dataset.num_horizons,
            dataset.time_weights.data(),
            fitted);
    }

    if (mode == ObjectiveMode::SurvivalMultiHorizonMonotone) {
        return survival_monotone_leaf_curve_pava(
            agg,
            dataset.num_horizons,
            dataset.time_weights.data(),
            fitted);
    }

    throw std::invalid_argument(
        "survival_leaf_curve_for_mode received a non-survival objective.");
}

bool feasible_survival_rows(
    const Dataset& dataset,
    const std::vector<int>& left,
    const std::vector<int>& right,
    int min_samples_leaf,
    double min_weight_leaf) {

    if (static_cast<int>(left.size()) < min_samples_leaf ||
        static_cast<int>(right.size()) < min_samples_leaf) {
        return false;
    }

    const SurvivalCurveAgg left_stats =
        compute_survival_stats_for_rows(dataset, left);
    const SurvivalCurveAgg right_stats =
        compute_survival_stats_for_rows(dataset, right);

    return feasible_survival_curve_agg(
               left_stats,
               dataset.num_horizons,
               min_samples_leaf,
               min_weight_leaf) &&
           feasible_survival_curve_agg(
               right_stats,
               dataset.num_horizons,
               min_samples_leaf,
               min_weight_leaf);
}

std::optional<Split> snap_split_to_grid(
    const Dataset& dataset,
    const std::vector<std::vector<double>>& thresholds,
    const Split& raw,
    bool require_active) {

    if (!raw.valid()) {
        if (require_active) {
            return std::nullopt;
        }

        return Split{};
    }

    if (!split_has_valid_feature(dataset, raw)) {
        return std::nullopt;
    }

    const std::vector<double>& grid_f =
        thresholds[static_cast<std::size_t>(raw.feature)];

    if (grid_f.empty()) {
        return std::nullopt;
    }

    auto it =
        std::lower_bound(
            grid_f.begin(),
            grid_f.end(),
            raw.threshold);

    double best_threshold = std::numeric_limits<double>::quiet_NaN();
    double best_dist = std::numeric_limits<double>::infinity();

    if (it != grid_f.end()) {
        best_threshold = *it;
        best_dist = std::abs(*it - raw.threshold);
    }

    if (it != grid_f.begin()) {
        auto prev = it;
        --prev;

        const double dist = std::abs(*prev - raw.threshold);

        if (dist < best_dist) {
            best_threshold = *prev;
            best_dist = dist;
        }
    }

    if (!std::isfinite(best_threshold)) {
        return std::nullopt;
    }

    return Split{raw.feature, best_threshold};
}

static constexpr int SURVIVAL_DEPTH2_PREFIX_BLOCK_SIZE = 256;
static constexpr int SURVIVAL_DEPTH2_SCAN_BLOCK_SIZE = 32;
static constexpr int SURVIVAL_DEPTH2_EVAL_BLOCK_SIZE = 256;
static constexpr int SURVIVAL_DEPTH2_AUTO_ROOT_BATCH_CAP = 4;

__device__ inline bool survival_candidate_better(
    double objective,
    int threshold_index,
    double best_objective,
    int best_threshold_index) {

    if (objective < best_objective) {
        return true;
    }

    return objective == best_objective &&
           threshold_index >= 0 &&
           (best_threshold_index < 0 ||
            threshold_index < best_threshold_index);
}

__device__ inline double survival_leaf_loss_device(
    const SurvivalCurveAgg& agg,
    int K,
    const double* alpha,
    int monotone) {

    return monotone != 0
        ? survival_monotone_leaf_loss_pava(agg, K, alpha)
        : survival_unconstrained_leaf_loss(agg, K, alpha);
}

__global__ void build_depth2_survival_prefix_contrib_selected_kernel(
    const double* __restrict__ survival_z,
    const double* __restrict__ survival_w,
    const int* __restrict__ ranks,
    const int* __restrict__ sorted_obs,
    int n,
    int p,
    int K,
    const int* __restrict__ thresh_feature,
    const int* __restrict__ thresh_split_pos,
    const int* __restrict__ selected_root_tidx,
    int selected_count,
    int total_prefix_entries,
    SurvivalCurveAgg* __restrict__ prefix_aggs) {

    const int gid =
        static_cast<int>(blockIdx.x) *
            static_cast<int>(blockDim.x) +
        static_cast<int>(threadIdx.x);

    if (gid >= total_prefix_entries) {
        return;
    }

    const int line_len = n + 1;
    const int pos = gid % line_len;

    int tmp = gid / line_len;
    const int side = tmp % 2;
    tmp /= 2;

    const int child_feature = tmp % p;
    const int local_root = tmp / p;

    SurvivalCurveAgg contribution = zero_survival_curve_agg();

    if (local_root < selected_count && child_feature < p && pos > 0) {
        const int root_tidx = selected_root_tidx[local_root];
        const int root_feature = thresh_feature[root_tidx];
        const int root_split_pos = thresh_split_pos[root_tidx];
        const int obs = sorted_obs[child_feature * n + (pos - 1)];

        const bool in_root_left = rank_goes_left(
            ranks,
            n,
            obs,
            root_feature,
            root_split_pos);

        const bool belongs_to_side =
            side == 0 ? in_root_left : !in_root_left;

        if (belongs_to_side) {
            add_survival_observation_to_agg(
                &contribution,
                obs,
                K,
                survival_z,
                survival_w);
        }
    }

    prefix_aggs[gid] = contribution;
}

__device__ inline void inclusive_scan_survival_curve_block_depth2(
    SurvivalCurveAgg* shared_scan,
    int K) {

    for (int offset = 1; offset < blockDim.x; offset <<= 1) {
        SurvivalCurveAgg previous = zero_survival_curve_agg();

        if (threadIdx.x >= offset) {
            previous = shared_scan[threadIdx.x - offset];
        }

        __syncthreads();

        if (threadIdx.x >= offset) {
            shared_scan[threadIdx.x] = add_survival_curve_aggs(
                previous,
                shared_scan[threadIdx.x],
                K);
        }

        __syncthreads();
    }
}

__global__ void segmented_scan_survival_curve_lines_kernel_depth2(
    SurvivalCurveAgg* __restrict__ prefix_aggs,
    int n,
    int p,
    int roots_in_batch,
    int K) {

    const int segment = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int total_segments = roots_in_batch * p * 2;

    if (segment >= total_segments) {
        return;
    }

    const int line_len = n + 1;
    const int base = segment * line_len;

    __shared__ SurvivalCurveAgg
        shared_scan[SURVIVAL_DEPTH2_SCAN_BLOCK_SIZE];
    __shared__ SurvivalCurveAgg shared_carry;

    if (tid == 0) {
        shared_carry = zero_survival_curve_agg();
    }

    __syncthreads();

    for (int tile_start = 0;
         tile_start < line_len;
         tile_start += blockDim.x) {

        const int remaining = line_len - tile_start;
        const int active =
            remaining < blockDim.x ? remaining : blockDim.x;
        const int pos = tile_start + tid;

        SurvivalCurveAgg value = zero_survival_curve_agg();

        if (tid < active) {
            value = prefix_aggs[base + pos];
        }

        shared_scan[tid] = value;
        __syncthreads();

        inclusive_scan_survival_curve_block_depth2(shared_scan, K);

        if (tid < active) {
            prefix_aggs[base + pos] = add_survival_curve_aggs(
                shared_carry,
                shared_scan[tid],
                K);
        }

        __syncthreads();

        if (active > 0 && tid == active - 1) {
            shared_carry = add_survival_curve_aggs(
                shared_carry,
                shared_scan[tid],
                K);
        }

        __syncthreads();
    }
}

__global__ void evaluate_depth2_survival_child_feature_prefix_kernel(
    const int* __restrict__ thresh_split_pos,
    const int* __restrict__ threshold_offsets,
    int selected_count,
    int n,
    int p,
    int K,
    const double* __restrict__ alpha,
    int monotone,
    double lambda_eff,
    int min_samples_leaf,
    double min_weight_leaf,
    const SurvivalCurveAgg* __restrict__ root_left,
    const SurvivalCurveAgg* __restrict__ root_right,
    const int* __restrict__ root_valid,
    const SurvivalCurveAgg* __restrict__ prefix_aggs,
    double* __restrict__ out_left_obj,
    double* __restrict__ out_left_loss,
    int* __restrict__ out_left_tidx,
    double* __restrict__ out_right_obj,
    double* __restrict__ out_right_loss,
    int* __restrict__ out_right_tidx) {

    const int job = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int local_root = job / p;
    const int child_feature = job - local_root * p;

    if (local_root >= selected_count || child_feature >= p) {
        return;
    }

    const std::size_t out_idx =
        static_cast<std::size_t>(local_root) *
            static_cast<std::size_t>(p) +
        static_cast<std::size_t>(child_feature);

    __shared__ double
        shared_left_obj[SURVIVAL_DEPTH2_EVAL_BLOCK_SIZE];
    __shared__ double
        shared_left_loss[SURVIVAL_DEPTH2_EVAL_BLOCK_SIZE];
    __shared__ int
        shared_left_tidx[SURVIVAL_DEPTH2_EVAL_BLOCK_SIZE];
    __shared__ double
        shared_right_obj[SURVIVAL_DEPTH2_EVAL_BLOCK_SIZE];
    __shared__ double
        shared_right_loss[SURVIVAL_DEPTH2_EVAL_BLOCK_SIZE];
    __shared__ int
        shared_right_tidx[SURVIVAL_DEPTH2_EVAL_BLOCK_SIZE];

    double best_left_obj = INFINITY;
    double best_left_loss = INFINITY;
    int best_left_tidx = -1;

    double best_right_obj = INFINITY;
    double best_right_loss = INFINITY;
    int best_right_tidx = -1;

    if (root_valid[local_root] != 0) {
        const int child_begin = threshold_offsets[child_feature];
        const int child_end = threshold_offsets[child_feature + 1];
        const SurvivalCurveAgg root_l = root_left[local_root];
        const SurvivalCurveAgg root_r = root_right[local_root];

        for (int child_tidx = child_begin + tid;
             child_tidx < child_end;
             child_tidx += blockDim.x) {

            const int split_pos = thresh_split_pos[child_tidx];
            const int ll_idx = depth2_prefix_index(
                local_root,
                p,
                child_feature,
                0,
                n,
                split_pos);
            const int rl_idx = depth2_prefix_index(
                local_root,
                p,
                child_feature,
                1,
                n,
                split_pos);

            const SurvivalCurveAgg ll = prefix_aggs[ll_idx];
            const SurvivalCurveAgg rl = prefix_aggs[rl_idx];
            const SurvivalCurveAgg lr = sub_survival_curve_aggs(
                root_l,
                ll,
                K);
            const SurvivalCurveAgg rr = sub_survival_curve_aggs(
                root_r,
                rl,
                K);

            if (feasible_survival_curve_agg(
                    ll,
                    K,
                    min_samples_leaf,
                    min_weight_leaf) &&
                feasible_survival_curve_agg(
                    lr,
                    K,
                    min_samples_leaf,
                    min_weight_leaf)) {

                const double loss =
                    survival_leaf_loss_device(ll, K, alpha, monotone) +
                    survival_leaf_loss_device(lr, K, alpha, monotone);
                const double objective = loss + lambda_eff;

                if (survival_candidate_better(
                        objective,
                        child_tidx,
                        best_left_obj,
                        best_left_tidx)) {
                    best_left_obj = objective;
                    best_left_loss = loss;
                    best_left_tidx = child_tidx;
                }
            }

            if (feasible_survival_curve_agg(
                    rl,
                    K,
                    min_samples_leaf,
                    min_weight_leaf) &&
                feasible_survival_curve_agg(
                    rr,
                    K,
                    min_samples_leaf,
                    min_weight_leaf)) {

                const double loss =
                    survival_leaf_loss_device(rl, K, alpha, monotone) +
                    survival_leaf_loss_device(rr, K, alpha, monotone);
                const double objective = loss + lambda_eff;

                if (survival_candidate_better(
                        objective,
                        child_tidx,
                        best_right_obj,
                        best_right_tidx)) {
                    best_right_obj = objective;
                    best_right_loss = loss;
                    best_right_tidx = child_tidx;
                }
            }
        }
    }

    shared_left_obj[tid] = best_left_obj;
    shared_left_loss[tid] = best_left_loss;
    shared_left_tidx[tid] = best_left_tidx;
    shared_right_obj[tid] = best_right_obj;
    shared_right_loss[tid] = best_right_loss;
    shared_right_tidx[tid] = best_right_tidx;

    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const int other = tid + stride;

            if (survival_candidate_better(
                    shared_left_obj[other],
                    shared_left_tidx[other],
                    shared_left_obj[tid],
                    shared_left_tidx[tid])) {
                shared_left_obj[tid] = shared_left_obj[other];
                shared_left_loss[tid] = shared_left_loss[other];
                shared_left_tidx[tid] = shared_left_tidx[other];
            }

            if (survival_candidate_better(
                    shared_right_obj[other],
                    shared_right_tidx[other],
                    shared_right_obj[tid],
                    shared_right_tidx[tid])) {
                shared_right_obj[tid] = shared_right_obj[other];
                shared_right_loss[tid] = shared_right_loss[other];
                shared_right_tidx[tid] = shared_right_tidx[other];
            }
        }

        __syncthreads();
    }

    if (tid == 0) {
        out_left_obj[out_idx] = shared_left_obj[0];
        out_left_loss[out_idx] = shared_left_loss[0];
        out_left_tidx[out_idx] = shared_left_tidx[0];
        out_right_obj[out_idx] = shared_right_obj[0];
        out_right_loss[out_idx] = shared_right_loss[0];
        out_right_tidx[out_idx] = shared_right_tidx[0];
    }
}

struct Depth1Best {
    double objective = std::numeric_limits<double>::infinity();
    double weighted_sse = std::numeric_limits<double>::infinity();
    int num_splits = 0;
    Split split;
};

struct Depth2Best {
    double objective = std::numeric_limits<double>::infinity();
    double weighted_sse = std::numeric_limits<double>::infinity();
    int num_splits = 0;
    Split root;
    Split left;
    Split right;
};

struct WarmStartDiagnostics {
    bool provided = false;
    bool feasible = false;
    bool used_as_candidate = false;
    bool improved_solution = false;
    double objective = std::numeric_limits<double>::infinity();
};

struct SearchDiagnostics {
    int num_pruned_nodes = 0;
    int num_evaluated_roots = 0;
    int num_evaluated_subtrees = 0;

    int num_candidate_roots = 0;
    int num_valid_roots = 0;
    int num_fully_evaluated_roots = 0;
    int num_block_bound_pruned_roots = 0;
    std::int64_t num_block_subproblems = 0;
    int num_bound_calls = 0;
    int bound_threads_used = 0;

    double bound_time_ms = 0.0;
    double lower_bound = 0.0;
    double initial_upper_bound =
        std::numeric_limits<double>::infinity();
    double minimum_root_bound =
        std::numeric_limits<double>::infinity();
    double maximum_root_bound =
        -std::numeric_limits<double>::infinity();
    double maximum_bound_validity_violation = 0.0;
};

struct PenalizedSingletonRootBound {
    double lower_bound = std::numeric_limits<double>::infinity();
    std::int64_t num_block_subproblems = 0;
};

inline double survival_singleton_leaf_loss(
    const SurvivalCurveAgg& agg,
    const double* alpha,
    int k) {

    const double a = survival_time_weight(alpha, k);

    if (!(a > 0.0) ||
        !(a == a && a != INFINITY && a != -INFINITY)) {
        return std::numeric_limits<double>::infinity();
    }

    double loss = a * agg.Q[k];

    if (agg.W[k] > 0.0) {
        loss -= a * agg.R[k] * agg.R[k] / agg.W[k];
    }

    if (loss < 0.0 &&
        loss > -1e-9 * (1.0 + std::abs(a * agg.Q[k]))) {
        loss = 0.0;
    }

    return loss;
}

PenalizedSingletonRootBound compute_penalized_singleton_root_bound(
    const Dataset& dataset,
    const RankThresholdGrid& grid,
    int root_tidx,
    const SurvivalCurveAgg& root_left_parent,
    const SurvivalCurveAgg& root_right_parent,
    double lambda_eff,
    int min_samples_leaf,
    double min_weight_leaf) {

    const int K = dataset.num_horizons;
    PenalizedSingletonRootBound out;

    if (K <= 0 || K > MAX_Q ||
        root_tidx < 0 ||
        root_tidx >= static_cast<int>(grid.threshold_feature.size())) {
        return out;
    }

    const double* alpha = dataset.time_weights.empty()
        ? nullptr
        : dataset.time_weights.data();

    double left_g0[MAX_Q];
    double left_g1[MAX_Q];
    double right_g0[MAX_Q];
    double right_g1[MAX_Q];

    for (int k = 0; k < K; ++k) {
        left_g0[k] = survival_singleton_leaf_loss(
            root_left_parent,
            alpha,
            k);
        right_g0[k] = survival_singleton_leaf_loss(
            root_right_parent,
            alpha,
            k);
        left_g1[k] = std::numeric_limits<double>::infinity();
        right_g1[k] = std::numeric_limits<double>::infinity();
        out.num_block_subproblems += 2;
    }

    const int root_feature =
        grid.threshold_feature[static_cast<std::size_t>(root_tidx)];
    const int root_split_pos =
        grid.threshold_split_pos[static_cast<std::size_t>(root_tidx)];

    const double* survival_z = dataset.survival_z.data();
    const double* survival_w = dataset.survival_w.data();

    for (int child_feature = 0;
         child_feature < dataset.p;
         ++child_feature) {

        SurvivalCurveAgg prefix_root_left = zero_survival_curve_agg();
        SurvivalCurveAgg prefix_root_right = zero_survival_curve_agg();
        int cursor = 0;

        const int child_begin =
            grid.threshold_offsets[static_cast<std::size_t>(child_feature)];
        const int child_end =
            grid.threshold_offsets[static_cast<std::size_t>(child_feature + 1)];
        const std::size_t sorted_base =
            static_cast<std::size_t>(child_feature * dataset.n);
        const std::size_t root_rank_base =
            static_cast<std::size_t>(root_feature * dataset.n);

        for (int child_tidx = child_begin;
             child_tidx < child_end;
             ++child_tidx) {

            const int child_split_pos =
                grid.threshold_split_pos[static_cast<std::size_t>(child_tidx)];

            while (cursor < child_split_pos) {
                const int obs = grid.sorted_obs[
                    sorted_base + static_cast<std::size_t>(cursor)];
                ++cursor;

                const bool belongs_to_root_left =
                    grid.ranks[root_rank_base +
                               static_cast<std::size_t>(obs)] < root_split_pos;

                add_survival_observation_to_agg(
                    belongs_to_root_left
                        ? &prefix_root_left
                        : &prefix_root_right,
                    obs,
                    K,
                    survival_z,
                    survival_w);
            }

            const SurvivalCurveAgg left_child_left = prefix_root_left;
            const SurvivalCurveAgg left_child_right =
                sub_survival_curve_aggs(
                    root_left_parent,
                    left_child_left,
                    K);
            const SurvivalCurveAgg right_child_left = prefix_root_right;
            const SurvivalCurveAgg right_child_right =
                sub_survival_curve_aggs(
                    root_right_parent,
                    right_child_left,
                    K);

            const bool left_split_feasible =
                feasible_survival_curve_agg(
                    left_child_left,
                    K,
                    min_samples_leaf,
                    min_weight_leaf) &&
                feasible_survival_curve_agg(
                    left_child_right,
                    K,
                    min_samples_leaf,
                    min_weight_leaf);

            const bool right_split_feasible =
                feasible_survival_curve_agg(
                    right_child_left,
                    K,
                    min_samples_leaf,
                    min_weight_leaf) &&
                feasible_survival_curve_agg(
                    right_child_right,
                    K,
                    min_samples_leaf,
                    min_weight_leaf);

            if (!left_split_feasible && !right_split_feasible) {
                continue;
            }

            for (int k = 0; k < K; ++k) {
                if (left_split_feasible) {
                    const double split_loss =
                        survival_singleton_leaf_loss(
                            left_child_left,
                            alpha,
                            k) +
                        survival_singleton_leaf_loss(
                            left_child_right,
                            alpha,
                            k);

                    if (split_loss < left_g1[k]) {
                        left_g1[k] = split_loss;
                    }

                    ++out.num_block_subproblems;
                }

                if (right_split_feasible) {
                    const double split_loss =
                        survival_singleton_leaf_loss(
                            right_child_left,
                            alpha,
                            k) +
                        survival_singleton_leaf_loss(
                            right_child_right,
                            alpha,
                            k);

                    if (split_loss < right_g1[k]) {
                        right_g1[k] = split_loss;
                    }

                    ++out.num_block_subproblems;
                }
            }
        }
    }

    double left_base = 0.0;
    double left_improvement = 0.0;
    double right_base = 0.0;
    double right_improvement = 0.0;

    for (int k = 0; k < K; ++k) {
        const double left_best = std::isfinite(left_g1[k])
            ? std::min(left_g0[k], left_g1[k])
            : left_g0[k];
        const double right_best = std::isfinite(right_g1[k])
            ? std::min(right_g0[k], right_g1[k])
            : right_g0[k];

        left_base += left_best;
        left_improvement += std::max(0.0, left_g0[k] - left_best);
        right_base += right_best;
        right_improvement += std::max(0.0, right_g0[k] - right_best);
    }

    const double left_bound =
        left_base + std::min(lambda_eff, left_improvement);
    const double right_bound =
        right_base + std::min(lambda_eff, right_improvement);

    out.lower_bound = lambda_eff + left_bound + right_bound;
    return out;
}

Depth1Best best_depth1_survival_curve_cpu(
    const Dataset& dataset,
    const std::vector<int>& rows,
    const std::vector<std::vector<double>>& thresholds,
    ObjectiveMode mode,
    double lambda_eff,
    int min_samples_leaf,
    double min_weight_leaf) {

    Depth1Best best;
    const SurvivalCurveAgg parent_stats =
        compute_survival_stats_for_rows(dataset, rows);

    best.weighted_sse =
        survival_leaf_loss_for_mode(dataset, parent_stats, mode);
    best.objective = best.weighted_sse;
    best.num_splits = 0;
    best.split = Split{};

    std::vector<int> left;
    std::vector<int> right;

    for (int f = 0; f < dataset.p; ++f) {
        const std::vector<double>& grid_f =
            thresholds[static_cast<std::size_t>(f)];

        for (double t : grid_f) {
            const Split split{f, t};
            split_rows(dataset, rows, split, &left, &right);

            if (!feasible_survival_rows(
                    dataset,
                    left,
                    right,
                    min_samples_leaf,
                    min_weight_leaf)) {
                continue;
            }

            const SurvivalCurveAgg left_stats =
                compute_survival_stats_for_rows(dataset, left);
            const SurvivalCurveAgg right_stats =
                compute_survival_stats_for_rows(dataset, right);

            const double loss =
                survival_leaf_loss_for_mode(dataset, left_stats, mode) +
                survival_leaf_loss_for_mode(dataset, right_stats, mode);
            const double obj = loss + lambda_eff;

            if (obj < best.objective) {
                best.objective = obj;
                best.weighted_sse = loss;
                best.num_splits = 1;
                best.split = split;
            }
        }
    }

    return best;
}

Depth2Best best_depth2_survival_curve_cpu(
    const Dataset& dataset,
    const std::vector<std::vector<double>>& thresholds,
    ObjectiveMode mode,
    double lambda_eff,
    int min_samples_leaf,
    double min_weight_leaf) {

    std::vector<int> all_rows(static_cast<std::size_t>(dataset.n));
    for (int i = 0; i < dataset.n; ++i) {
        all_rows[static_cast<std::size_t>(i)] = i;
    }

    Depth2Best best;
    const SurvivalCurveAgg total_stats =
        compute_survival_stats_for_rows(dataset, all_rows);

    best.weighted_sse =
        survival_leaf_loss_for_mode(dataset, total_stats, mode);
    best.objective = best.weighted_sse;
    best.num_splits = 0;
    best.root = Split{};
    best.left = Split{};
    best.right = Split{};

    std::vector<int> root_left;
    std::vector<int> root_right;

    for (int f = 0; f < dataset.p; ++f) {
        const std::vector<double>& grid_f =
            thresholds[static_cast<std::size_t>(f)];

        for (double t : grid_f) {
            const Split root{f, t};
            split_rows(
                dataset,
                all_rows,
                root,
                &root_left,
                &root_right);

            if (!feasible_survival_rows(
                    dataset,
                    root_left,
                    root_right,
                    min_samples_leaf,
                    min_weight_leaf)) {
                continue;
            }

            const Depth1Best left_best =
                best_depth1_survival_curve_cpu(
                    dataset,
                    root_left,
                    thresholds,
                    mode,
                    lambda_eff,
                    min_samples_leaf,
                    min_weight_leaf);

            const Depth1Best right_best =
                best_depth1_survival_curve_cpu(
                    dataset,
                    root_right,
                    thresholds,
                    mode,
                    lambda_eff,
                    min_samples_leaf,
                    min_weight_leaf);

            const double loss =
                left_best.weighted_sse + right_best.weighted_sse;
            const int num_splits =
                1 + left_best.num_splits + right_best.num_splits;
            const double obj =
                loss + lambda_eff * static_cast<double>(num_splits);

            if (obj < best.objective) {
                best.objective = obj;
                best.weighted_sse = loss;
                best.num_splits = num_splits;
                best.root = root;
                best.left = left_best.split;
                best.right = right_best.split;
            }
        }
    }

    return best;
}

std::optional<Depth1Best> evaluate_fixed_optional_survival_child_split(
    const Dataset& dataset,
    const std::vector<int>& rows,
    const Split& split,
    ObjectiveMode mode,
    double lambda_eff,
    int min_samples_leaf,
    double min_weight_leaf) {

    Depth1Best out;
    const SurvivalCurveAgg parent_stats =
        compute_survival_stats_for_rows(dataset, rows);

    out.weighted_sse =
        survival_leaf_loss_for_mode(dataset, parent_stats, mode);
    out.objective = out.weighted_sse;
    out.num_splits = 0;
    out.split = Split{};

    if (!split.valid()) {
        return out;
    }

    if (!split_has_valid_feature(dataset, split)) {
        return std::nullopt;
    }

    std::vector<int> left;
    std::vector<int> right;
    split_rows(dataset, rows, split, &left, &right);

    if (!feasible_survival_rows(
            dataset,
            left,
            right,
            min_samples_leaf,
            min_weight_leaf)) {
        return std::nullopt;
    }

    const SurvivalCurveAgg left_stats =
        compute_survival_stats_for_rows(dataset, left);
    const SurvivalCurveAgg right_stats =
        compute_survival_stats_for_rows(dataset, right);

    out.weighted_sse =
        survival_leaf_loss_for_mode(dataset, left_stats, mode) +
        survival_leaf_loss_for_mode(dataset, right_stats, mode);
    out.objective = out.weighted_sse + lambda_eff;
    out.num_splits = 1;
    out.split = split;
    return out;
}

std::optional<Depth2Best> evaluate_warm_start_survival_depth2(
    const Dataset& dataset,
    const std::vector<std::vector<double>>& thresholds,
    const WarmStartTree& warm_start,
    ObjectiveMode mode,
    double lambda_eff,
    int min_samples_leaf,
    double min_weight_leaf) {

    const auto root = snap_split_to_grid(
        dataset,
        thresholds,
        Split{warm_start.root_feature, warm_start.root_threshold},
        true);

    if (!root.has_value()) {
        return std::nullopt;
    }

    std::vector<int> all_rows(static_cast<std::size_t>(dataset.n));
    for (int i = 0; i < dataset.n; ++i) {
        all_rows[static_cast<std::size_t>(i)] = i;
    }

    std::vector<int> root_left;
    std::vector<int> root_right;
    split_rows(dataset, all_rows, *root, &root_left, &root_right);

    if (!feasible_survival_rows(
            dataset,
            root_left,
            root_right,
            min_samples_leaf,
            min_weight_leaf)) {
        return std::nullopt;
    }

    const auto left_split = snap_split_to_grid(
        dataset,
        thresholds,
        Split{warm_start.left_feature, warm_start.left_threshold},
        false);
    const auto right_split = snap_split_to_grid(
        dataset,
        thresholds,
        Split{warm_start.right_feature, warm_start.right_threshold},
        false);

    if (!left_split.has_value() || !right_split.has_value()) {
        return std::nullopt;
    }

    const auto left_best = evaluate_fixed_optional_survival_child_split(
        dataset,
        root_left,
        *left_split,
        mode,
        lambda_eff,
        min_samples_leaf,
        min_weight_leaf);
    const auto right_best = evaluate_fixed_optional_survival_child_split(
        dataset,
        root_right,
        *right_split,
        mode,
        lambda_eff,
        min_samples_leaf,
        min_weight_leaf);

    if (!left_best.has_value() || !right_best.has_value()) {
        return std::nullopt;
    }

    Depth2Best out;
    out.weighted_sse =
        left_best->weighted_sse + right_best->weighted_sse;
    out.num_splits =
        1 + left_best->num_splits + right_best->num_splits;
    out.objective =
        out.weighted_sse +
        lambda_eff * static_cast<double>(out.num_splits);
    out.root = *root;
    out.left = left_best->split;
    out.right = right_best->split;
    return out;
}

Depth1Best best_depth1_subtree_cpu(
    const Dataset& dataset,
    const std::vector<int>& rows,
    const std::vector<std::vector<double>>& thresholds,
    double lambda_eff,
    int min_samples_leaf,
    double min_weight_leaf) {

    Depth1Best best;

    const LeafAgg parent_stats =
        compute_stats_for_rows(dataset, rows);

    best.weighted_sse =
        leaf_loss_from_agg(parent_stats, dataset.q);

    best.objective = best.weighted_sse;
    best.num_splits = 0;
    best.split = Split{};

    std::vector<int> left;
    std::vector<int> right;

    for (int f = 0; f < dataset.p; ++f) {
        const std::vector<double>& grid_f =
            thresholds[static_cast<std::size_t>(f)];

        for (double t : grid_f) {
            const Split split{f, t};

            split_rows(dataset, rows, split, &left, &right);

            if (!feasible_rows(dataset, left, right, min_samples_leaf, min_weight_leaf)) {
                continue;
            }

            const LeafAgg left_stats =
                compute_stats_for_rows(dataset, left);

            const LeafAgg right_stats =
                compute_stats_for_rows(dataset, right);

            const double sse =
                leaf_loss_from_agg(left_stats, dataset.q) +
                leaf_loss_from_agg(right_stats, dataset.q);

            const double obj = sse + lambda_eff;

            if (obj < best.objective) {
                best.objective = obj;
                best.weighted_sse = sse;
                best.num_splits = 1;
                best.split = split;
            }
        }
    }

    return best;
}

Depth2Best best_depth2_tree_cpu(
    const Dataset& dataset,
    const std::vector<std::vector<double>>& thresholds,
    double lambda_eff,
    int min_samples_leaf,
    double min_weight_leaf) {

    std::vector<int> all_rows(static_cast<std::size_t>(dataset.n));

    for (int i = 0; i < dataset.n; ++i) {
        all_rows[static_cast<std::size_t>(i)] = i;
    }

    Depth2Best best;

    const LeafAgg total_stats =
        compute_stats_for_rows(dataset, all_rows);

    best.weighted_sse =
        leaf_loss_from_agg(total_stats, dataset.q);

    best.objective = best.weighted_sse;
    best.num_splits = 0;
    best.root = Split{};
    best.left = Split{};
    best.right = Split{};

    std::vector<int> root_left;
    std::vector<int> root_right;

    for (int f = 0; f < dataset.p; ++f) {
        const std::vector<double>& grid_f =
            thresholds[static_cast<std::size_t>(f)];

        for (double t : grid_f) {
            const Split root{f, t};

            split_rows(
                dataset,
                all_rows,
                root,
                &root_left,
                &root_right);

            if (!feasible_rows(dataset, root_left, root_right, min_samples_leaf, min_weight_leaf)) {
                continue;
            }

            const Depth1Best left_best =
                best_depth1_subtree_cpu(
                    dataset,
                    root_left,
                    thresholds,
                    lambda_eff,
                    min_samples_leaf,
                    min_weight_leaf);

            const Depth1Best right_best =
                best_depth1_subtree_cpu(
                    dataset,
                    root_right,
                    thresholds,
                    lambda_eff,
                    min_samples_leaf,
                    min_weight_leaf);

            const double sse =
                left_best.weighted_sse +
                right_best.weighted_sse;

            const int num_splits =
                1 + left_best.num_splits + right_best.num_splits;

            const double obj =
                sse + lambda_eff * static_cast<double>(num_splits);

            if (obj < best.objective) {
                best.objective = obj;
                best.weighted_sse = sse;
                best.num_splits = num_splits;
                best.root = root;
                best.left = left_best.split;
                best.right = right_best.split;
            }
        }
    }

    return best;
}

std::optional<Depth1Best> evaluate_fixed_optional_child_split(
    const Dataset& dataset,
    const std::vector<int>& rows,
    const Split& split,
    double lambda_eff,
    int min_samples_leaf,
    double min_weight_leaf) {

    Depth1Best out;

    const LeafAgg parent_stats =
        compute_stats_for_rows(dataset, rows);

    out.weighted_sse =
        leaf_loss_from_agg(parent_stats, dataset.q);

    out.objective = out.weighted_sse;
    out.num_splits = 0;
    out.split = Split{};

    if (!split.valid()) {
        return out;
    }

    if (!split_has_valid_feature(dataset, split)) {
        return std::nullopt;
    }

    std::vector<int> left;
    std::vector<int> right;

    split_rows(dataset, rows, split, &left, &right);

    if (!feasible_rows(dataset, left, right, min_samples_leaf, min_weight_leaf)) {
        return std::nullopt;
    }

    const LeafAgg left_stats =
        compute_stats_for_rows(dataset, left);

    const LeafAgg right_stats =
        compute_stats_for_rows(dataset, right);

    out.weighted_sse =
        leaf_loss_from_agg(left_stats, dataset.q) +
        leaf_loss_from_agg(right_stats, dataset.q);

    out.objective = out.weighted_sse + lambda_eff;
    out.num_splits = 1;
    out.split = split;

    return out;
}

std::optional<Depth2Best> evaluate_warm_start_depth2(
    const Dataset& dataset,
    const std::vector<std::vector<double>>& thresholds,
    const WarmStartTree& warm_start,
    double lambda_eff,
    int min_samples_leaf,
    double min_weight_leaf) {

    const auto root =
        snap_split_to_grid(
            dataset,
            thresholds,
            Split{
                warm_start.root_feature,
                warm_start.root_threshold
            },
            true);

    if (!root.has_value()) {
        return std::nullopt;
    }

    std::vector<int> all_rows(static_cast<std::size_t>(dataset.n));

    for (int i = 0; i < dataset.n; ++i) {
        all_rows[static_cast<std::size_t>(i)] = i;
    }

    std::vector<int> root_left;
    std::vector<int> root_right;

    split_rows(
        dataset,
        all_rows,
        *root,
        &root_left,
        &root_right);

    if (!feasible_rows(dataset, root_left, root_right, min_samples_leaf, min_weight_leaf)) {
        return std::nullopt;
    }

    const auto left_split =
        snap_split_to_grid(
            dataset,
            thresholds,
            Split{
                warm_start.left_feature,
                warm_start.left_threshold
            },
            false);

    if (!left_split.has_value()) {
        return std::nullopt;
    }

    const auto right_split =
        snap_split_to_grid(
            dataset,
            thresholds,
            Split{
                warm_start.right_feature,
                warm_start.right_threshold
            },
            false);

    if (!right_split.has_value()) {
        return std::nullopt;
    }

    const auto left_best =
        evaluate_fixed_optional_child_split(
            dataset,
            root_left,
            *left_split,
            lambda_eff,
            min_samples_leaf,
            min_weight_leaf);

    if (!left_best.has_value()) {
        return std::nullopt;
    }

    const auto right_best =
        evaluate_fixed_optional_child_split(
            dataset,
            root_right,
            *right_split,
            lambda_eff,
            min_samples_leaf,
            min_weight_leaf);

    if (!right_best.has_value()) {
        return std::nullopt;
    }

    Depth2Best out;

    out.weighted_sse =
        left_best->weighted_sse +
        right_best->weighted_sse;

    out.num_splits =
        1 +
        left_best->num_splits +
        right_best->num_splits;

    out.objective =
        out.weighted_sse +
        lambda_eff * static_cast<double>(out.num_splits);

    out.root = *root;
    out.left = left_best->split;
    out.right = right_best->split;

    return out;
}

TreeConfig make_empty_tree_config() {
    TreeConfig cfg{};
    return cfg;
}

TreeConfig config_from_depth2_best(
    const Depth2Best& best) {

    TreeConfig cfg = make_empty_tree_config();

    cfg.root_feature = best.root.feature;
    cfg.root_threshold = best.root.threshold;

    cfg.left_feature = best.left.feature;
    cfg.left_threshold = best.left.threshold;

    cfg.right_feature = best.right.feature;
    cfg.right_threshold = best.right.threshold;

    return cfg;
}

void append_leaf_summary(
    const Dataset& dataset,
    const std::vector<int>& rows,
    SolveResult* result) {

    const LeafAgg stats =
        compute_stats_for_rows(dataset, rows);

    result->leaf_counts.push_back(stats.count);
    result->leaf_masses.push_back(stats.m);

    for (int a = 0; a < dataset.q; ++a) {
        double centroid = 0.0;

        if (stats.m > 0.0) {
            centroid = stats.s[a] / stats.m;
        }

        result->leaf_centroids.push_back(centroid);
    }
}

void fill_leaf_summaries_depth2(
    const Dataset& dataset,
    const TreeConfig& config,
    SolveResult* result) {

    result->leaf_counts.clear();
    result->leaf_masses.clear();
    result->leaf_centroids.clear();

    std::vector<int> all_rows(static_cast<std::size_t>(dataset.n));

    for (int i = 0; i < dataset.n; ++i) {
        all_rows[static_cast<std::size_t>(i)] = i;
    }

    if (config.root_feature < 0) {
        append_leaf_summary(dataset, all_rows, result);
        result->num_leaves = 1;
        return;
    }

    std::vector<int> root_left;
    std::vector<int> root_right;

    split_rows(
        dataset,
        all_rows,
        Split{config.root_feature, config.root_threshold},
        &root_left,
        &root_right);

    if (config.left_feature >= 0) {
        std::vector<int> ll;
        std::vector<int> lr;

        split_rows(
            dataset,
            root_left,
            Split{config.left_feature, config.left_threshold},
            &ll,
            &lr);

        append_leaf_summary(dataset, ll, result);
        append_leaf_summary(dataset, lr, result);
    } else {
        append_leaf_summary(dataset, root_left, result);
    }

    if (config.right_feature >= 0) {
        std::vector<int> rl;
        std::vector<int> rr;

        split_rows(
            dataset,
            root_right,
            Split{config.right_feature, config.right_threshold},
            &rl,
            &rr);

        append_leaf_summary(dataset, rl, result);
        append_leaf_summary(dataset, rr, result);
    } else {
        append_leaf_summary(dataset, root_right, result);
    }

    result->num_leaves =
        static_cast<int>(result->leaf_counts.size());
}

void append_survival_leaf_summary(
    const Dataset& dataset,
    const std::vector<int>& rows,
    int leaf_id,
    ObjectiveMode mode,
    SolveResult* result) {

    const SurvivalCurveAgg stats =
        compute_survival_stats_for_rows(dataset, rows);

    double fitted[MAX_Q];
    const double loss = survival_leaf_curve_for_mode(
        dataset,
        stats,
        mode,
        fitted);

    if (!std::isfinite(loss)) {
        throw std::runtime_error(
            "Non-finite survival leaf loss during result assembly.");
    }

    result->leaf_ids.push_back(leaf_id);
    result->leaf_counts.push_back(stats.count);
    result->leaf_masses.push_back(
        survival_curve_total_weight(stats, dataset.num_horizons));

    for (int k = 0; k < dataset.num_horizons; ++k) {
        result->leaf_survival_curves.push_back(fitted[k]);
        result->leaf_centroids.push_back(fitted[k]);
        result->leaf_horizon_weights.push_back(stats.W[k]);
    }
}

void fill_survival_leaf_summaries_depth2(
    const Dataset& dataset,
    const TreeConfig& config,
    ObjectiveMode mode,
    SolveResult* result) {

    result->leaf_ids.clear();
    result->leaf_counts.clear();
    result->leaf_masses.clear();
    result->leaf_centroids.clear();
    result->leaf_survival_curves.clear();
    result->leaf_horizon_weights.clear();

    std::vector<int> all_rows(static_cast<std::size_t>(dataset.n));
    for (int i = 0; i < dataset.n; ++i) {
        all_rows[static_cast<std::size_t>(i)] = i;
    }

    if (config.root_feature < 0) {
        append_survival_leaf_summary(dataset, all_rows, 0, mode, result);
        result->num_leaves = 1;
        return;
    }

    std::vector<int> root_left;
    std::vector<int> root_right;
    split_rows(
        dataset,
        all_rows,
        Split{config.root_feature, config.root_threshold},
        &root_left,
        &root_right);

    if (config.left_feature >= 0) {
        std::vector<int> ll;
        std::vector<int> lr;
        split_rows(
            dataset,
            root_left,
            Split{config.left_feature, config.left_threshold},
            &ll,
            &lr);
        append_survival_leaf_summary(dataset, ll, 0, mode, result);
        append_survival_leaf_summary(dataset, lr, 1, mode, result);
    } else {
        append_survival_leaf_summary(dataset, root_left, 0, mode, result);
    }

    if (config.right_feature >= 0) {
        std::vector<int> rl;
        std::vector<int> rr;
        split_rows(
            dataset,
            root_right,
            Split{config.right_feature, config.right_threshold},
            &rl,
            &rr);
        append_survival_leaf_summary(dataset, rl, 2, mode, result);
        append_survival_leaf_summary(dataset, rr, 3, mode, result);
    } else {
        append_survival_leaf_summary(dataset, root_right, 2, mode, result);
    }

    result->num_leaves = static_cast<int>(result->leaf_counts.size());
}

void fill_legacy_predictions_depth2(
    const Dataset& dataset,
    SolveResult* result) {

    if (dataset.q != 1 || result->leaf_centroids.empty()) {
        return;
    }

    const double nan =
        std::numeric_limits<double>::quiet_NaN();

    result->config.pred_LL = nan;
    result->config.pred_LR = nan;
    result->config.pred_RL = nan;
    result->config.pred_RR = nan;

    if (result->config.root_feature < 0) {
        result->config.pred_LL = result->leaf_centroids[0];
        return;
    }

    int leaf_id = 0;

    if (result->config.left_feature >= 0) {
        result->config.pred_LL =
            result->leaf_centroids[static_cast<std::size_t>(leaf_id++)];

        result->config.pred_LR =
            result->leaf_centroids[static_cast<std::size_t>(leaf_id++)];
    } else {
        result->config.pred_LL =
            result->leaf_centroids[static_cast<std::size_t>(leaf_id++)];
    }

    if (result->config.right_feature >= 0) {
        result->config.pred_RL =
            result->leaf_centroids[static_cast<std::size_t>(leaf_id++)];

        result->config.pred_RR =
            result->leaf_centroids[static_cast<std::size_t>(leaf_id++)];
    } else {
        result->config.pred_RL =
            result->leaf_centroids[static_cast<std::size_t>(leaf_id++)];
    }
}

ObjectiveMode normalized_objective_mode(
    const SolverOptions& options) {

    if (options.ncut_corrected) {
        return ObjectiveMode::NCutVariableLeaf;
    }

    return options.objective_mode;
}

void populate_common_result_fields(
    SolveResult* result,
    const Dataset& dataset,
    const SolverOptions& options,
    BackendMode backend,
    double runtime_ms) {

    const ObjectiveMode omode =
        normalized_objective_mode(options);

    result->depth = 2;
    result->q = dataset.q;
    result->lambda_eff = effective_lambda_from_options(options);
    result->error = result->objective;

    result->original_n = dataset.original_n > 0 ? dataset.original_n : dataset.n;
    result->n_positive_weight =
        dataset.n_positive_weight > 0 ? dataset.n_positive_weight : dataset.n;
    result->n_zero_weight_dropped = dataset.n_zero_weight_dropped;
    result->weight_sum = dataset.weight_sum;
    result->weight_max = dataset.weight_max;
    result->survival_mode = options.survival_mode ||
        is_survival_curve_objective(omode);
    result->tau = options.tau;
    result->num_horizons = dataset.num_horizons;
    result->time_grid = dataset.time_grid;
    result->time_weights = dataset.time_weights;

    result->mode = solve_mode_to_string(options.mode);
    result->objective_mode =
        (options.survival_mode && dataset.q == 1 &&
         !is_survival_curve_objective(omode))
            ? "survival_ipcw_brier"
            : objective_mode_to_string(omode);

    if (omode == ObjectiveMode::SurvivalMultiHorizonMonotone) {
        result->core_objective = "multi_horizon_ipcw_brier_monotone_pava";
    } else if (omode ==
               ObjectiveMode::SurvivalMultiHorizonUnconstrained) {
        result->core_objective =
            "multi_horizon_ipcw_brier_unconstrained";
    } else {
        result->core_objective =
            dataset.q == 1
                ? "weighted_scalar_sse"
                : "weighted_multioutput_sse";
    }

    result->backend = backend_mode_to_string(backend);

    result->runtime_ms = runtime_ms;
}

SolveResult solve_subtree_from_best(
    const Dataset& dataset,
    const SolverOptions& options,
    const Depth2Best& best,
    BackendMode backend,
    double runtime_ms,
    const WarmStartDiagnostics& warm_diag,
    const SearchDiagnostics& search_diag) {

    SolveResult result{};

    result.objective = best.objective;
    result.weighted_sse = best.weighted_sse;
    result.num_splits = best.num_splits;
    result.penalty =
        effective_lambda_from_options(options) *
        static_cast<double>(best.num_splits);

    result.config = config_from_depth2_best(best);

    fill_leaf_summaries_depth2(dataset, result.config, &result);
    fill_legacy_predictions_depth2(dataset, &result);

    result.global_optimality_certified =
        options.mode == SolveMode::Exact;

    result.warm_start_provided = warm_diag.provided;
    result.warm_start_feasible = warm_diag.feasible;
    result.warm_start_used_as_candidate = warm_diag.used_as_candidate;
    result.warm_start_improved_solution = warm_diag.improved_solution;
    result.warm_start_objective = warm_diag.objective;

    result.num_pruned_nodes = search_diag.num_pruned_nodes;
    result.num_evaluated_roots = search_diag.num_evaluated_roots;
    result.num_evaluated_subtrees = search_diag.num_evaluated_subtrees;

    populate_common_result_fields(
        &result,
        dataset,
        options,
        backend,
        runtime_ms);

    return result;
}

SolveResult solve_subtree_survival_from_best(
    const Dataset& dataset,
    const SolverOptions& options,
    const Depth2Best& best,
    BackendMode backend,
    double runtime_ms,
    const WarmStartDiagnostics& warm_diag,
    const SearchDiagnostics& search_diag) {

    SolveResult result{};
    result.objective = best.objective;
    result.weighted_sse = best.weighted_sse;
    result.num_splits = best.num_splits;
    result.penalty =
        effective_lambda_from_options(options) *
        static_cast<double>(best.num_splits);
    result.config = config_from_depth2_best(best);

    fill_survival_leaf_summaries_depth2(
        dataset,
        result.config,
        options.objective_mode,
        &result);

    result.global_optimality_certified =
        options.mode == SolveMode::Exact;
    result.warm_start_provided = warm_diag.provided;
    result.warm_start_feasible = warm_diag.feasible;
    result.warm_start_used_as_candidate = warm_diag.used_as_candidate;
    result.warm_start_improved_solution = warm_diag.improved_solution;
    result.warm_start_objective = warm_diag.objective;
    result.num_pruned_nodes = search_diag.num_pruned_nodes;
    result.num_evaluated_roots = search_diag.num_evaluated_roots;
    result.num_evaluated_subtrees = search_diag.num_evaluated_subtrees;

    switch (options.time_block_bound_mode) {
        case TimeBlockBoundMode::None:
            result.time_block_bound_mode = "none";
            break;
        case TimeBlockBoundMode::DiagnosticPenalized:
            result.time_block_bound_mode = "diagnostic-penalized";
            break;
        case TimeBlockBoundMode::Penalized:
            result.time_block_bound_mode = "penalized";
            break;
    }
    result.time_block_partition = "singleton";
    result.lower_bound = search_diag.lower_bound;
    result.upper_bound = best.objective;
    result.optimality_gap = std::max(
        0.0,
        result.upper_bound - result.lower_bound);
    result.num_bound_calls = search_diag.num_bound_calls;
    result.bound_time_ms = search_diag.bound_time_ms;
    result.bound_threads_used = search_diag.bound_threads_used;
    result.num_candidate_roots = search_diag.num_candidate_roots;
    result.num_valid_roots = search_diag.num_valid_roots;
    result.num_fully_evaluated_roots =
        search_diag.num_fully_evaluated_roots;
    result.num_block_bound_pruned_roots =
        search_diag.num_block_bound_pruned_roots;
    result.num_block_subproblems =
        search_diag.num_block_subproblems;
    result.initial_upper_bound = search_diag.initial_upper_bound;
    result.minimum_root_bound = search_diag.minimum_root_bound;
    result.maximum_root_bound = search_diag.maximum_root_bound;
    result.maximum_bound_validity_violation =
        search_diag.maximum_bound_validity_violation;

    populate_common_result_fields(
        &result,
        dataset,
        options,
        backend,
        runtime_ms);

    return result;
}

[[maybe_unused]] Depth2Best best_from_prefix_outputs(
    const std::vector<int>& threshold_feature,
    const std::vector<double>& threshold_value,
    const std::vector<int>& root_valid,
    const std::vector<double>& root_left_loss,
    const std::vector<double>& root_right_loss,
    const std::vector<double>& left_obj,
    const std::vector<double>& left_sse,
    const std::vector<int>& left_tidx,
    const std::vector<double>& right_obj,
    const std::vector<double>& right_sse,
    const std::vector<int>& right_tidx,
    int p,
    double lambda_eff,
    double no_split_objective,
    double no_split_sse) {

    Depth2Best best;
    best.objective = no_split_objective;
    best.weighted_sse = no_split_sse;
    best.num_splits = 0;
    best.root = Split{};
    best.left = Split{};
    best.right = Split{};

    const int num_thresholds =
        static_cast<int>(threshold_feature.size());

    int best_root_tidx = -1;
    int best_left_tidx = -1;
    int best_right_tidx = -1;

    for (int root_tidx = 0; root_tidx < num_thresholds; ++root_tidx) {
        if (root_valid[static_cast<std::size_t>(root_tidx)] == 0) {
            continue;
        }

        double best_left_obj =
            root_left_loss[static_cast<std::size_t>(root_tidx)];

        double best_left_sse = best_left_obj;
        int chosen_left_tidx = -1;

        double best_right_obj =
            root_right_loss[static_cast<std::size_t>(root_tidx)];

        double best_right_sse = best_right_obj;
        int chosen_right_tidx = -1;

        for (int child_feature = 0; child_feature < p; ++child_feature) {
            const std::size_t idx =
                static_cast<std::size_t>(root_tidx) *
                    static_cast<std::size_t>(p) +
                static_cast<std::size_t>(child_feature);

            if (left_obj[idx] < best_left_obj) {
                best_left_obj = left_obj[idx];
                best_left_sse = left_sse[idx];
                chosen_left_tidx = left_tidx[idx];
            }

            if (right_obj[idx] < best_right_obj) {
                best_right_obj = right_obj[idx];
                best_right_sse = right_sse[idx];
                chosen_right_tidx = right_tidx[idx];
            }
        }

        const int num_splits =
            1 +
            (chosen_left_tidx >= 0 ? 1 : 0) +
            (chosen_right_tidx >= 0 ? 1 : 0);

        const double sse =
            best_left_sse +
            best_right_sse;

        const double obj =
            sse + lambda_eff * static_cast<double>(num_splits);

        if (obj < best.objective) {
            best.objective = obj;
            best.weighted_sse = sse;
            best.num_splits = num_splits;
            best_root_tidx = root_tidx;
            best_left_tidx = chosen_left_tidx;
            best_right_tidx = chosen_right_tidx;
        }
    }

    if (best_root_tidx >= 0) {
        best.root.feature =
            threshold_feature[static_cast<std::size_t>(best_root_tidx)];

        best.root.threshold =
            threshold_value[static_cast<std::size_t>(best_root_tidx)];

        if (best_left_tidx >= 0) {
            best.left.feature =
                threshold_feature[static_cast<std::size_t>(best_left_tidx)];

            best.left.threshold =
                threshold_value[static_cast<std::size_t>(best_left_tidx)];
        }

        if (best_right_tidx >= 0) {
            best.right.feature =
                threshold_feature[static_cast<std::size_t>(best_right_tidx)];

            best.right.threshold =
                threshold_value[static_cast<std::size_t>(best_right_tidx)];
        }
    }

    return best;
}

WarmStartDiagnostics maybe_improve_with_warm_start(
    const Dataset& dataset,
    const std::vector<std::vector<double>>& thresholds,
    const std::optional<WarmStartTree>& warm_start,
    double lambda_eff,
    int min_samples_leaf,
    double min_weight_leaf,
    Depth2Best* best) {

    WarmStartDiagnostics diag;
    diag.provided = warm_start.has_value();

    if (!warm_start.has_value()) {
        return diag;
    }

    const auto ws =
        evaluate_warm_start_depth2(
            dataset,
            thresholds,
            *warm_start,
            lambda_eff,
            min_samples_leaf,
            min_weight_leaf);

    if (!ws.has_value()) {
        return diag;
    }

    diag.feasible = true;
    diag.used_as_candidate = true;
    diag.objective = ws->objective;

    if (ws->objective < best->objective) {
        *best = *ws;
        diag.improved_solution = true;
    }

    return diag;
}

int choose_root_batch_size(
    int n,
    int p,
    int num_thresholds,
    int requested) {

    if (num_thresholds <= 0) {
        return 0;
    }

    if (requested > 0) {
        return std::min(requested, num_thresholds);
    }

    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;

    check_cuda_status(
        cudaMemGetInfo(&free_bytes, &total_bytes),
        "cudaMemGetInfo");

    const std::size_t entry_bytes =
        sizeof(int) + sizeof(LeafAgg);

    const std::size_t entries_per_root =
        static_cast<std::size_t>(p) *
        static_cast<std::size_t>(2) *
        static_cast<std::size_t>(n + 1);

    if (entries_per_root == 0) {
        return 1;
    }

    const std::size_t bytes_per_root =
        entries_per_root * entry_bytes;

    if (bytes_per_root == 0) {
        return 1;
    }

    const std::size_t hard_budget =
        static_cast<std::size_t>(
            static_cast<double>(free_bytes) * 0.85);

    if (bytes_per_root > hard_budget) {
        throw std::runtime_error(
            "Depth-2 prefix materialization for one root does not fit in GPU memory. "
            "Use --mode heuristic with smaller OST_MAX_THRESHOLDS_PER_FEATURE, "
            "reduce p/q/n, or use a streaming depth2 implementation.");
    }

    const std::size_t budget =
        static_cast<std::size_t>(
            static_cast<double>(free_bytes) * 0.35);

    int batch =
        static_cast<int>(
            std::max<std::size_t>(
                1,
                budget / bytes_per_root));

    batch = std::min(batch, num_thresholds);

#if DEPTH2_AUTO_ROOT_BATCH_CAP > 0
    batch = std::min(batch, DEPTH2_AUTO_ROOT_BATCH_CAP);
#endif

    return std::max(1, batch);
}

void thrust_segmented_scan_prefix_aggs(
    int* d_keys,
    LeafAgg* d_aggs,
    int total_entries,
    int n,
    int p,
    int roots_in_batch,
    int q) {

    (void)d_keys;

    const int line_len = n + 1;

    if (line_len <= 0) {
        throw std::runtime_error(
            "Invalid line_len in depth2 prefix scan.");
    }

    if (total_entries % line_len != 0) {
        throw std::runtime_error(
            "Depth-2 prefix scan received inconsistent total_entries.");
    }

    const int expected_segments =
        roots_in_batch * p * 2;

    const int actual_segments =
        total_entries / line_len;

    if (actual_segments != expected_segments) {
        throw std::runtime_error(
            "Depth-2 prefix scan segment count mismatch.");
    }

    segmented_scan_leafagg_lines_kernel_depth2<<<
        expected_segments,
        DEPTH2_SCAN_BLOCK_SIZE>>>(
        d_aggs,
        n,
        p,
        roots_in_batch,
        q);

    check_cuda_status(
        cudaGetLastError(),
        "segmented_scan_leafagg_lines_kernel_depth2 launch");

    check_cuda_status(
        cudaDeviceSynchronize(),
        "segmented_scan_leafagg_lines_kernel_depth2 synchronize");
}

double brute_force_monotone_leaf_loss(
    const SurvivalCurveAgg& agg,
    int K,
    const double* alpha) {

    int active[MAX_Q];
    int m = 0;
    double constant_term = 0.0;

    for (int k = 0; k < K; ++k) {
        const double a = alpha == nullptr ? 1.0 : alpha[k];
        constant_term += a * agg.Q[k];

        if (agg.W[k] > 0.0) {
            active[m++] = k;
        }
    }

    if (m == 0) {
        return constant_term;
    }

    const unsigned int masks =
        m == 1 ? 1U : (1U << static_cast<unsigned int>(m - 1));
    double best = std::numeric_limits<double>::infinity();

    for (unsigned int mask = 0; mask < masks; ++mask) {
        double explained = 0.0;
        double previous_mean = std::numeric_limits<double>::infinity();
        bool feasible = true;
        int start = 0;

        while (start < m) {
            int end = start;

            while (end + 1 < m &&
                   ((mask >> static_cast<unsigned int>(end)) & 1U) == 0U) {
                ++end;
            }

            double block_weight = 0.0;
            double block_sum = 0.0;

            for (int j = start; j <= end; ++j) {
                const int k = active[j];
                const double a = alpha == nullptr ? 1.0 : alpha[k];
                block_weight += a * agg.W[k];
                block_sum += a * agg.R[k];
            }

            const double mean = block_sum / block_weight;

            if (previous_mean + 1e-12 < mean) {
                feasible = false;
                break;
            }

            previous_mean = mean;
            explained += block_sum * block_sum / block_weight;
            start = end + 1;
        }

        if (feasible) {
            best = std::min(best, constant_term - explained);
        }
    }

    if (best < 0.0 && best > -1e-9 * (1.0 + constant_term)) {
        best = 0.0;
    }

    return best;
}

void require_test_close(
    double actual,
    double expected,
    const char* label) {

    const double tolerance =
        1e-9 * (1.0 + std::max(std::abs(actual), std::abs(expected)));

    if (!std::isfinite(actual) ||
        !std::isfinite(expected) ||
        std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(
            std::string("survival self-test failed: ") + label);
    }
}

double brute_force_depth2_survival_objective(
    const Dataset& dataset,
    ObjectiveMode mode,
    double lambda_eff,
    int min_samples_leaf,
    double min_weight_leaf) {

    const RankThresholdGrid grid = build_rank_threshold_grid(
        dataset,
        min_samples_leaf,
        0);

    std::vector<int> all_rows(static_cast<std::size_t>(dataset.n));
    for (int i = 0; i < dataset.n; ++i) {
        all_rows[static_cast<std::size_t>(i)] = i;
    }

    const SurvivalCurveAgg total =
        compute_survival_stats_for_rows(dataset, all_rows);
    double best = survival_leaf_loss_for_mode(dataset, total, mode);

    std::vector<Split> candidates;
    for (int f = 0; f < dataset.p; ++f) {
        for (double t : grid.thresholds_by_feature[static_cast<std::size_t>(f)]) {
            candidates.push_back(Split{f, t});
        }
    }

    std::vector<int> root_left;
    std::vector<int> root_right;

    for (const Split& root : candidates) {
        split_rows(dataset, all_rows, root, &root_left, &root_right);

        if (!feasible_survival_rows(
                dataset,
                root_left,
                root_right,
                min_samples_leaf,
                min_weight_leaf)) {
            continue;
        }

        std::vector<std::optional<Split>> left_choices(1, std::nullopt);
        std::vector<std::optional<Split>> right_choices(1, std::nullopt);

        for (const Split& child : candidates) {
            std::vector<int> a;
            std::vector<int> b;

            split_rows(dataset, root_left, child, &a, &b);
            if (feasible_survival_rows(
                    dataset,
                    a,
                    b,
                    min_samples_leaf,
                    min_weight_leaf)) {
                left_choices.push_back(child);
            }

            split_rows(dataset, root_right, child, &a, &b);
            if (feasible_survival_rows(
                    dataset,
                    a,
                    b,
                    min_samples_leaf,
                    min_weight_leaf)) {
                right_choices.push_back(child);
            }
        }

        for (const auto& left_choice : left_choices) {
            std::vector<std::vector<int>> left_leaves;

            if (left_choice.has_value()) {
                std::vector<int> a;
                std::vector<int> b;
                split_rows(dataset, root_left, *left_choice, &a, &b);
                left_leaves.push_back(std::move(a));
                left_leaves.push_back(std::move(b));
            } else {
                left_leaves.push_back(root_left);
            }

            for (const auto& right_choice : right_choices) {
                std::vector<std::vector<int>> leaves = left_leaves;

                if (right_choice.has_value()) {
                    std::vector<int> a;
                    std::vector<int> b;
                    split_rows(dataset, root_right, *right_choice, &a, &b);
                    leaves.push_back(std::move(a));
                    leaves.push_back(std::move(b));
                } else {
                    leaves.push_back(root_right);
                }

                double loss = 0.0;
                for (const auto& rows : leaves) {
                    loss += survival_leaf_loss_for_mode(
                        dataset,
                        compute_survival_stats_for_rows(dataset, rows),
                        mode);
                }

                const int splits =
                    1 + (left_choice.has_value() ? 1 : 0) +
                    (right_choice.has_value() ? 1 : 0);
                best = std::min(
                    best,
                    loss + lambda_eff * static_cast<double>(splits));
            }
        }
    }

    return best;
}

}

SolveResult solve_subtree_weighted_tree_cpu_reference(
    const Dataset& dataset_input,
    const std::optional<WarmStartTree>& warm_start,
    const SolverOptions& options_input) {

    SolverOptions options = options_input;
    options.backend = BackendMode::CPUReference;

    if (is_survival_curve_objective(options.objective_mode)) {
        return solve_subtree_survival_curve_cpu_reference(
            dataset_input,
            warm_start,
            options);
    }

    if (!std::isfinite(options.min_weight_leaf) ||
        options.min_weight_leaf < 0.0) {
        throw std::invalid_argument(
            "min_weight_leaf must be finite and >= 0.");
    }

    if (options.use_eig_pruning_lb) {
        throw std::invalid_argument(
            "--eig-pruning-lb is not implemented for depth2 CPU reference.");
    }

    const auto t0 = std::chrono::steady_clock::now();

    Dataset dataset = ensure_spectral_dataset(dataset_input);

    const LeafAgg total_stats =
        compute_stats_all(dataset);

    if (!feasible_leaf_agg(
            total_stats,
            options.min_samples_leaf,
            options.min_weight_leaf)) {
        throw std::invalid_argument(
            "No feasible root leaf: total positive-weight mass/count is below "
            "min_samples_leaf or min_weight_leaf.");
    }

    const double lambda_eff =
        effective_lambda_from_options(options);

    const RankThresholdGrid threshold_grid =
        build_rank_threshold_grid(
            dataset,
            options.min_samples_leaf,
            candidate_threshold_cap_from_options(options));

    SearchDiagnostics search_diag;
    search_diag.num_evaluated_roots =
        static_cast<int>(threshold_grid.threshold_feature.size());

    search_diag.num_evaluated_subtrees =
        search_diag.num_evaluated_roots * 2 * dataset.p;

    Depth2Best best =
        best_depth2_tree_cpu(
            dataset,
            threshold_grid.thresholds_by_feature,
            lambda_eff,
            options.min_samples_leaf,
            options.min_weight_leaf);

    WarmStartDiagnostics warm_diag =
        maybe_improve_with_warm_start(
            dataset,
            threshold_grid.thresholds_by_feature,
            warm_start,
            lambda_eff,
            options.min_samples_leaf,
            options.min_weight_leaf,
            &best);

    const auto t1 = std::chrono::steady_clock::now();

    const double runtime_ms =
        std::chrono::duration_cast<
            std::chrono::duration<double, std::milli>>(t1 - t0)
            .count();

    return solve_subtree_from_best(
        dataset,
        options,
        best,
        BackendMode::CPUReference,
        runtime_ms,
        warm_diag,
        search_diag);
}

SolveResult solve_subtree_survival_curve_cpu_reference(
    const Dataset& dataset_input,
    const std::optional<WarmStartTree>& warm_start,
    const SolverOptions& options_input) {

    SolverOptions options = options_input;
    options.backend = BackendMode::CPUReference;
    options.depth = 2;
    options.survival_mode = true;

    if (!is_survival_curve_objective(options.objective_mode)) {
        throw std::invalid_argument(
            "Multi-horizon CPU solver requires an unconstrained or monotone "
            "survival objective mode.");
    }

    if (!std::isfinite(options.min_weight_leaf) ||
        options.min_weight_leaf < 0.0) {
        throw std::invalid_argument(
            "min_weight_leaf must be finite and >= 0.");
    }

    if (options.use_eig_pruning_lb) {
        throw std::invalid_argument(
            "--eig-pruning-lb is not implemented for multi-horizon depth2 CPU.");
    }

    const auto t0 = std::chrono::steady_clock::now();

    Dataset prepared = dataset_input;

    if (!options.time_weights.empty()) {
        prepared.time_weights = options.time_weights;
    }

    if (!options.time_grid.empty()) {
        prepared.time_grid = options.time_grid;
    }

    Dataset dataset = ensure_survival_curve_dataset(prepared);
    const SurvivalCurveAgg total_stats =
        compute_survival_stats_all(dataset);

    if (!feasible_survival_curve_agg(
            total_stats,
            dataset.num_horizons,
            options.min_samples_leaf,
            options.min_weight_leaf)) {
        throw std::invalid_argument(
            "No feasible root leaf for the multi-horizon objective.");
    }

    const double lambda_eff = effective_lambda_from_options(options);
    const RankThresholdGrid threshold_grid = build_rank_threshold_grid(
        dataset,
        options.min_samples_leaf,
        candidate_threshold_cap_from_options(options));

    SearchDiagnostics search_diag;
    search_diag.num_evaluated_roots =
        static_cast<int>(threshold_grid.threshold_feature.size());
    search_diag.num_evaluated_subtrees =
        search_diag.num_evaluated_roots * 2 * dataset.p;

    Depth2Best best = best_depth2_survival_curve_cpu(
        dataset,
        threshold_grid.thresholds_by_feature,
        options.objective_mode,
        lambda_eff,
        options.min_samples_leaf,
        options.min_weight_leaf);

    WarmStartDiagnostics warm_diag;
    warm_diag.provided = warm_start.has_value();

    if (warm_start.has_value()) {
        const auto ws = evaluate_warm_start_survival_depth2(
            dataset,
            threshold_grid.thresholds_by_feature,
            *warm_start,
            options.objective_mode,
            lambda_eff,
            options.min_samples_leaf,
            options.min_weight_leaf);

        if (ws.has_value()) {
            warm_diag.feasible = true;
            warm_diag.used_as_candidate = true;
            warm_diag.objective = ws->objective;

            if (ws->objective < best.objective) {
                best = *ws;
                warm_diag.improved_solution = true;
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double runtime_ms =
        std::chrono::duration_cast<
            std::chrono::duration<double, std::milli>>(t1 - t0)
            .count();

    return solve_subtree_survival_from_best(
        dataset,
        options,
        best,
        BackendMode::CPUReference,
        runtime_ms,
        warm_diag,
        search_diag);
}

SolveResult solve_subtree_survival_curve_gpu(
    const Dataset& dataset_input,
    const std::optional<WarmStartTree>& warm_start,
    const SolverOptions& options_input) {

    SolverOptions options = options_input;
    options.backend = BackendMode::CUDA;
    options.depth = 2;
    options.survival_mode = true;

    if (!is_survival_curve_objective(options.objective_mode)) {
        throw std::invalid_argument(
            "Multi-horizon CUDA solver requires an unconstrained or monotone "
            "survival objective mode.");
    }

    if (!std::isfinite(options.min_weight_leaf) ||
        options.min_weight_leaf < 0.0) {
        throw std::invalid_argument(
            "min_weight_leaf must be finite and >= 0.");
    }

    if (options.use_eig_pruning_lb) {
        throw std::invalid_argument(
            "--eig-pruning-lb is not implemented for multi-horizon depth2 CUDA.");
    }

    const auto t0 = std::chrono::steady_clock::now();

    Dataset prepared = dataset_input;

    if (!options.time_weights.empty()) {
        prepared.time_weights = options.time_weights;
    }

    if (!options.time_grid.empty()) {
        prepared.time_grid = options.time_grid;
    }

    Dataset dataset = ensure_survival_curve_dataset(prepared);
    const int K = dataset.num_horizons;

    const SurvivalCurveAgg total_stats =
        compute_survival_stats_all(dataset);

    if (!feasible_survival_curve_agg(
            total_stats,
            K,
            options.min_samples_leaf,
            options.min_weight_leaf)) {
        throw std::invalid_argument(
            "No feasible root leaf for the multi-horizon objective.");
    }

    const double lambda_eff = effective_lambda_from_options(options);
    const RankThresholdGrid threshold_grid = build_rank_threshold_grid(
        dataset,
        options.min_samples_leaf,
        candidate_threshold_cap_from_options(options));

    const int num_thresholds =
        static_cast<int>(threshold_grid.threshold_feature.size());

    SearchDiagnostics search_diag;
    search_diag.num_candidate_roots = num_thresholds;
    search_diag.num_evaluated_roots = num_thresholds;
    search_diag.num_evaluated_subtrees =
        num_thresholds * 2 * dataset.p;

    Depth2Best best;
    best.weighted_sse = survival_leaf_loss_for_mode(
        dataset,
        total_stats,
        options.objective_mode);
    best.objective = best.weighted_sse;
    best.num_splits = 0;
    best.root = Split{};
    best.left = Split{};
    best.right = Split{};

    WarmStartDiagnostics warm_diag;
    warm_diag.provided = warm_start.has_value();
    bool warm_start_evaluated_early = false;
    search_diag.initial_upper_bound = best.objective;
    search_diag.lower_bound = best.objective;

    if (num_thresholds == 0) {
        const auto t1 = std::chrono::steady_clock::now();
        const double runtime_ms =
            std::chrono::duration_cast<
                std::chrono::duration<double, std::milli>>(t1 - t0)
                .count();

        return solve_subtree_survival_from_best(
            dataset,
            options,
            best,
            BackendMode::CUDA,
            runtime_ms,
            warm_diag,
            search_diag);
    }

    std::vector<SurvivalCurveAgg> root_left(
        static_cast<std::size_t>(num_thresholds));
    std::vector<SurvivalCurveAgg> root_right(
        static_cast<std::size_t>(num_thresholds));
    std::vector<double> root_left_loss(
        static_cast<std::size_t>(num_thresholds),
        std::numeric_limits<double>::infinity());
    std::vector<double> root_right_loss(
        static_cast<std::size_t>(num_thresholds),
        std::numeric_limits<double>::infinity());
    std::vector<int> root_valid(
        static_cast<std::size_t>(num_thresholds),
        0);

    for (int root_tidx = 0; root_tidx < num_thresholds; ++root_tidx) {
        SurvivalCurveAgg left = zero_survival_curve_agg();
        SurvivalCurveAgg right = zero_survival_curve_agg();

        const int root_feature =
            threshold_grid.threshold_feature[
                static_cast<std::size_t>(root_tidx)];
        const int root_split_pos =
            threshold_grid.threshold_split_pos[
                static_cast<std::size_t>(root_tidx)];

        for (int obs = 0; obs < dataset.n; ++obs) {
            const bool goes_left =
                threshold_grid.ranks[static_cast<std::size_t>(
                    root_feature * dataset.n + obs)] < root_split_pos;
            SurvivalCurveAgg* target = goes_left ? &left : &right;

            add_survival_observation_to_agg(
                target,
                obs,
                K,
                dataset.survival_z.data(),
                dataset.survival_w.data());
        }

        root_left[static_cast<std::size_t>(root_tidx)] = left;
        root_right[static_cast<std::size_t>(root_tidx)] = right;

        if (!feasible_survival_curve_agg(
                left,
                K,
                options.min_samples_leaf,
                options.min_weight_leaf) ||
            !feasible_survival_curve_agg(
                right,
                K,
                options.min_samples_leaf,
                options.min_weight_leaf)) {
            continue;
        }

        root_valid[static_cast<std::size_t>(root_tidx)] = 1;
        root_left_loss[static_cast<std::size_t>(root_tidx)] =
            survival_leaf_loss_for_mode(
                dataset,
                left,
                options.objective_mode);
        root_right_loss[static_cast<std::size_t>(root_tidx)] =
            survival_leaf_loss_for_mode(
                dataset,
                right,
                options.objective_mode);
    }

    int num_valid_roots = 0;
    double initial_upper_bound = best.objective;

    for (int root_tidx = 0; root_tidx < num_thresholds; ++root_tidx) {
        if (root_valid[static_cast<std::size_t>(root_tidx)] == 0) {
            continue;
        }

        ++num_valid_roots;
        const double stump_loss =
            root_left_loss[static_cast<std::size_t>(root_tidx)] +
            root_right_loss[static_cast<std::size_t>(root_tidx)];
        const double stump_objective = stump_loss + lambda_eff;
        initial_upper_bound = std::min(
            initial_upper_bound,
            stump_objective);

        if (options.time_block_bound_mode ==
                TimeBlockBoundMode::Penalized &&
            stump_objective < best.objective) {
            best.objective = stump_objective;
            best.weighted_sse = stump_loss;
            best.num_splits = 1;
            best.root = Split{
                threshold_grid.threshold_feature[
                    static_cast<std::size_t>(root_tidx)],
                threshold_grid.threshold_value[
                    static_cast<std::size_t>(root_tidx)]};
            best.left = Split{};
            best.right = Split{};
        }
    }

    if (options.time_block_bound_mode ==
            TimeBlockBoundMode::Penalized &&
        warm_start.has_value()) {
        warm_start_evaluated_early = true;
        const auto ws = evaluate_warm_start_survival_depth2(
            dataset,
            threshold_grid.thresholds_by_feature,
            *warm_start,
            options.objective_mode,
            lambda_eff,
            options.min_samples_leaf,
            options.min_weight_leaf);

        if (ws.has_value()) {
            warm_diag.feasible = true;
            warm_diag.used_as_candidate = true;
            warm_diag.objective = ws->objective;

            if (ws->objective < best.objective) {
                best = *ws;
                warm_diag.improved_solution = true;
            }
        }
    }

    if (options.time_block_bound_mode ==
        TimeBlockBoundMode::Penalized) {
        initial_upper_bound = best.objective;
    }

    search_diag.num_valid_roots = num_valid_roots;
    search_diag.num_fully_evaluated_roots = num_valid_roots;
    search_diag.initial_upper_bound = initial_upper_bound;

    std::vector<double> root_block_lower_bound(
        static_cast<std::size_t>(num_thresholds),
        std::numeric_limits<double>::infinity());

    if (options.time_block_bound_mode !=
        TimeBlockBoundMode::None) {

        const auto bound_t0 = std::chrono::steady_clock::now();

        std::vector<std::int64_t> root_block_subproblems(
            static_cast<std::size_t>(num_thresholds),
            0);

        const unsigned hardware_threads =
            std::max(1U, std::thread::hardware_concurrency());
        const int auto_threads = std::min(
            16,
            static_cast<int>(hardware_threads));
        const int requested_threads = options.bound_threads > 0
            ? options.bound_threads
            : auto_threads;
        const int worker_count = std::max(
            1,
            std::min(num_valid_roots, requested_threads));

        search_diag.bound_threads_used = worker_count;
        std::atomic<int> next_root{0};

        auto bound_worker = [&]() {
            while (true) {
                const int root_tidx = next_root.fetch_add(
                    1,
                    std::memory_order_relaxed);

                if (root_tidx >= num_thresholds) {
                    break;
                }

                if (root_valid[static_cast<std::size_t>(root_tidx)] == 0) {
                    continue;
                }

                const PenalizedSingletonRootBound root_bound =
                    compute_penalized_singleton_root_bound(
                        dataset,
                        threshold_grid,
                        root_tidx,
                        root_left[static_cast<std::size_t>(root_tidx)],
                        root_right[static_cast<std::size_t>(root_tidx)],
                        lambda_eff,
                        options.min_samples_leaf,
                        options.min_weight_leaf);

                root_block_lower_bound[static_cast<std::size_t>(root_tidx)] =
                    root_bound.lower_bound;
                root_block_subproblems[static_cast<std::size_t>(root_tidx)] =
                    root_bound.num_block_subproblems;
            }
        };

        std::vector<std::thread> bound_workers;
        bound_workers.reserve(static_cast<std::size_t>(worker_count));

        for (int worker = 0; worker < worker_count; ++worker) {
            bound_workers.emplace_back(bound_worker);
        }

        for (std::thread& worker : bound_workers) {
            worker.join();
        }

        for (int root_tidx = 0; root_tidx < num_thresholds; ++root_tidx) {
            if (root_valid[static_cast<std::size_t>(root_tidx)] == 0) {
                continue;
            }

            const double root_bound =
                root_block_lower_bound[static_cast<std::size_t>(root_tidx)];

            ++search_diag.num_bound_calls;
            search_diag.num_block_subproblems +=
                root_block_subproblems[static_cast<std::size_t>(root_tidx)];
            search_diag.minimum_root_bound = std::min(
                search_diag.minimum_root_bound,
                root_bound);
            search_diag.maximum_root_bound = std::max(
                search_diag.maximum_root_bound,
                root_bound);
        }

        const auto bound_t1 = std::chrono::steady_clock::now();
        search_diag.bound_time_ms =
            std::chrono::duration_cast<
                std::chrono::duration<double, std::milli>>(
                    bound_t1 - bound_t0)
                .count();

        search_diag.lower_bound = std::min(
            best.objective,
            search_diag.minimum_root_bound);
    }

    const bool use_packed_selected_roots =
        options.time_block_bound_mode == TimeBlockBoundMode::Penalized;

    std::vector<int> roots_to_evaluate;

    if (use_packed_selected_roots) {
        roots_to_evaluate.reserve(
            static_cast<std::size_t>(num_thresholds));

        for (int root_tidx = 0; root_tidx < num_thresholds; ++root_tidx) {
            if (root_valid[static_cast<std::size_t>(root_tidx)] == 0) {
                continue;
            }

            const double root_bound =
                root_block_lower_bound[static_cast<std::size_t>(root_tidx)];
            const double tolerance =
                options.bound_tolerance *
                (1.0 + std::max(
                    std::abs(root_bound),
                    std::abs(best.objective)));

            if (std::isfinite(root_bound) &&
                root_bound > best.objective + tolerance) {
                ++search_diag.num_block_bound_pruned_roots;
                ++search_diag.num_pruned_nodes;
                continue;
            }

            roots_to_evaluate.push_back(root_tidx);
        }

        search_diag.num_evaluated_roots =
            static_cast<int>(roots_to_evaluate.size());
        search_diag.num_evaluated_subtrees =
            static_cast<int>(roots_to_evaluate.size()) * 2 * dataset.p;
        search_diag.num_fully_evaluated_roots =
            static_cast<int>(roots_to_evaluate.size());
    }

    const int num_roots_to_evaluate =
        use_packed_selected_roots
            ? static_cast<int>(roots_to_evaluate.size())
            : num_thresholds;

    if (num_roots_to_evaluate == 0) {
        search_diag.lower_bound = best.objective;

        const auto t1 = std::chrono::steady_clock::now();
        const double runtime_ms =
            std::chrono::duration_cast<
                std::chrono::duration<double, std::milli>>(t1 - t0)
                .count();

        SolveResult result = solve_subtree_survival_from_best(
            dataset,
            options,
            best,
            BackendMode::CUDA,
            runtime_ms,
            warm_diag,
            search_diag);
        result.gpu_solve_ms = runtime_ms;
        result.gpu_memory_bytes = 0;
        return result;
    }

    const int root_batch_cap = std::max(
        1,
        std::min(
            num_roots_to_evaluate,
            options.max_root_batch_size > 0
                ? options.max_root_batch_size
                : SURVIVAL_DEPTH2_AUTO_ROOT_BATCH_CAP));

    const std::size_t nK =
        static_cast<std::size_t>(dataset.n) *
        static_cast<std::size_t>(K);
    const std::size_t np =
        static_cast<std::size_t>(dataset.n) *
        static_cast<std::size_t>(dataset.p);
    const std::size_t prefix_entries_cap =
        static_cast<std::size_t>(root_batch_cap) *
        static_cast<std::size_t>(dataset.p) * 2ULL *
        static_cast<std::size_t>(dataset.n + 1);
    const std::size_t pair_entries_cap =
        static_cast<std::size_t>(root_batch_cap) *
        static_cast<std::size_t>(dataset.p);

    double* d_survival_z = nullptr;
    double* d_survival_w = nullptr;
    double* d_alpha = nullptr;
    int* d_ranks = nullptr;
    int* d_sorted_obs = nullptr;
    int* d_thresh_feature = nullptr;
    int* d_thresh_split_pos = nullptr;
    int* d_threshold_offsets = nullptr;
    int* d_selected_root_tidx = nullptr;
    SurvivalCurveAgg* d_root_left = nullptr;
    SurvivalCurveAgg* d_root_right = nullptr;
    int* d_root_valid = nullptr;
    SurvivalCurveAgg* d_prefix_aggs = nullptr;
    double* d_out_left_obj = nullptr;
    double* d_out_left_loss = nullptr;
    int* d_out_left_tidx = nullptr;
    double* d_out_right_obj = nullptr;
    double* d_out_right_loss = nullptr;
    int* d_out_right_tidx = nullptr;

    const auto cleanup = [&]() {
        if (d_survival_z) cudaFree(d_survival_z);
        if (d_survival_w) cudaFree(d_survival_w);
        if (d_alpha) cudaFree(d_alpha);
        if (d_ranks) cudaFree(d_ranks);
        if (d_sorted_obs) cudaFree(d_sorted_obs);
        if (d_thresh_feature) cudaFree(d_thresh_feature);
        if (d_thresh_split_pos) cudaFree(d_thresh_split_pos);
        if (d_threshold_offsets) cudaFree(d_threshold_offsets);
        if (d_selected_root_tidx) cudaFree(d_selected_root_tidx);
        if (d_root_left) cudaFree(d_root_left);
        if (d_root_right) cudaFree(d_root_right);
        if (d_root_valid) cudaFree(d_root_valid);
        if (d_prefix_aggs) cudaFree(d_prefix_aggs);
        if (d_out_left_obj) cudaFree(d_out_left_obj);
        if (d_out_left_loss) cudaFree(d_out_left_loss);
        if (d_out_left_tidx) cudaFree(d_out_left_tidx);
        if (d_out_right_obj) cudaFree(d_out_right_obj);
        if (d_out_right_loss) cudaFree(d_out_right_loss);
        if (d_out_right_tidx) cudaFree(d_out_right_tidx);
    };

    std::size_t gpu_memory_bytes = 0;

    try {
        const std::size_t survival_bytes = nK * sizeof(double);
        const std::size_t alpha_bytes =
            static_cast<std::size_t>(K) * sizeof(double);
        const std::size_t ranks_bytes = np * sizeof(int);
        const std::size_t threshold_int_bytes =
            static_cast<std::size_t>(num_thresholds) * sizeof(int);
        const std::size_t offsets_bytes =
            static_cast<std::size_t>(dataset.p + 1) * sizeof(int);
        const std::size_t selected_bytes =
            static_cast<std::size_t>(root_batch_cap) * sizeof(int);
        const std::size_t root_agg_bytes =
            static_cast<std::size_t>(root_batch_cap) *
            sizeof(SurvivalCurveAgg);
        const std::size_t root_valid_bytes =
            static_cast<std::size_t>(root_batch_cap) * sizeof(int);
        const std::size_t prefix_bytes =
            prefix_entries_cap * sizeof(SurvivalCurveAgg);
        const std::size_t pair_double_bytes =
            pair_entries_cap * sizeof(double);
        const std::size_t pair_int_bytes =
            pair_entries_cap * sizeof(int);

        check_cuda_status(
            cudaMalloc(
                reinterpret_cast<void**>(&d_survival_z),
                survival_bytes),
            "cudaMalloc d_survival_z");
        check_cuda_status(
            cudaMalloc(
                reinterpret_cast<void**>(&d_survival_w),
                survival_bytes),
            "cudaMalloc d_survival_w");
        check_cuda_status(
            cudaMalloc(
                reinterpret_cast<void**>(&d_alpha),
                alpha_bytes),
            "cudaMalloc d_alpha");
        check_cuda_status(
            cudaMalloc(
                reinterpret_cast<void**>(&d_ranks),
                ranks_bytes),
            "cudaMalloc d_ranks survival");
        check_cuda_status(
            cudaMalloc(
                reinterpret_cast<void**>(&d_sorted_obs),
                ranks_bytes),
            "cudaMalloc d_sorted_obs survival");
        check_cuda_status(
            cudaMalloc(
                reinterpret_cast<void**>(&d_thresh_feature),
                threshold_int_bytes),
            "cudaMalloc d_thresh_feature survival");
        check_cuda_status(
            cudaMalloc(
                reinterpret_cast<void**>(&d_thresh_split_pos),
                threshold_int_bytes),
            "cudaMalloc d_thresh_split_pos survival");
        check_cuda_status(
            cudaMalloc(
                reinterpret_cast<void**>(&d_threshold_offsets),
                offsets_bytes),
            "cudaMalloc d_threshold_offsets survival");
        check_cuda_status(
            cudaMalloc(
                reinterpret_cast<void**>(&d_selected_root_tidx),
                selected_bytes),
            "cudaMalloc d_selected_root_tidx survival");
        check_cuda_status(
            cudaMalloc(
                reinterpret_cast<void**>(&d_root_left),
                root_agg_bytes),
            "cudaMalloc d_root_left survival");
        check_cuda_status(
            cudaMalloc(
                reinterpret_cast<void**>(&d_root_right),
                root_agg_bytes),
            "cudaMalloc d_root_right survival");
        check_cuda_status(
            cudaMalloc(
                reinterpret_cast<void**>(&d_root_valid),
                root_valid_bytes),
            "cudaMalloc d_root_valid survival");
        check_cuda_status(
            cudaMalloc(
                reinterpret_cast<void**>(&d_prefix_aggs),
                prefix_bytes),
            "cudaMalloc d_prefix_aggs survival");
        check_cuda_status(
            cudaMalloc(
                reinterpret_cast<void**>(&d_out_left_obj),
                pair_double_bytes),
            "cudaMalloc d_out_left_obj survival");
        check_cuda_status(
            cudaMalloc(
                reinterpret_cast<void**>(&d_out_left_loss),
                pair_double_bytes),
            "cudaMalloc d_out_left_loss survival");
        check_cuda_status(
            cudaMalloc(
                reinterpret_cast<void**>(&d_out_left_tidx),
                pair_int_bytes),
            "cudaMalloc d_out_left_tidx survival");
        check_cuda_status(
            cudaMalloc(
                reinterpret_cast<void**>(&d_out_right_obj),
                pair_double_bytes),
            "cudaMalloc d_out_right_obj survival");
        check_cuda_status(
            cudaMalloc(
                reinterpret_cast<void**>(&d_out_right_loss),
                pair_double_bytes),
            "cudaMalloc d_out_right_loss survival");
        check_cuda_status(
            cudaMalloc(
                reinterpret_cast<void**>(&d_out_right_tidx),
                pair_int_bytes),
            "cudaMalloc d_out_right_tidx survival");

        gpu_memory_bytes =
            2 * survival_bytes + alpha_bytes +
            2 * ranks_bytes + 2 * threshold_int_bytes + offsets_bytes +
            selected_bytes + 2 * root_agg_bytes + root_valid_bytes +
            prefix_bytes + 4 * pair_double_bytes + 2 * pair_int_bytes;

        check_cuda_status(
            cudaMemcpy(
                d_survival_z,
                dataset.survival_z.data(),
                survival_bytes,
                cudaMemcpyHostToDevice),
            "cudaMemcpy survival_z");
        check_cuda_status(
            cudaMemcpy(
                d_survival_w,
                dataset.survival_w.data(),
                survival_bytes,
                cudaMemcpyHostToDevice),
            "cudaMemcpy survival_w");
        check_cuda_status(
            cudaMemcpy(
                d_alpha,
                dataset.time_weights.data(),
                alpha_bytes,
                cudaMemcpyHostToDevice),
            "cudaMemcpy time_weights");
        check_cuda_status(
            cudaMemcpy(
                d_ranks,
                threshold_grid.ranks.data(),
                ranks_bytes,
                cudaMemcpyHostToDevice),
            "cudaMemcpy ranks survival");
        check_cuda_status(
            cudaMemcpy(
                d_sorted_obs,
                threshold_grid.sorted_obs.data(),
                ranks_bytes,
                cudaMemcpyHostToDevice),
            "cudaMemcpy sorted_obs survival");
        check_cuda_status(
            cudaMemcpy(
                d_thresh_feature,
                threshold_grid.threshold_feature.data(),
                threshold_int_bytes,
                cudaMemcpyHostToDevice),
            "cudaMemcpy threshold_feature survival");
        check_cuda_status(
            cudaMemcpy(
                d_thresh_split_pos,
                threshold_grid.threshold_split_pos.data(),
                threshold_int_bytes,
                cudaMemcpyHostToDevice),
            "cudaMemcpy threshold_split_pos survival");
        check_cuda_status(
            cudaMemcpy(
                d_threshold_offsets,
                threshold_grid.threshold_offsets.data(),
                offsets_bytes,
                cudaMemcpyHostToDevice),
            "cudaMemcpy threshold_offsets survival");

        std::vector<double> out_left_obj(pair_entries_cap);
        std::vector<double> out_left_loss(pair_entries_cap);
        std::vector<int> out_left_tidx(pair_entries_cap);
        std::vector<double> out_right_obj(pair_entries_cap);
        std::vector<double> out_right_loss(pair_entries_cap);
        std::vector<int> out_right_tidx(pair_entries_cap);
        std::vector<int> selected_root_tidx(
            static_cast<std::size_t>(root_batch_cap));
        std::vector<SurvivalCurveAgg> selected_root_left(
            use_packed_selected_roots
                ? static_cast<std::size_t>(root_batch_cap)
                : 0U);
        std::vector<SurvivalCurveAgg> selected_root_right(
            use_packed_selected_roots
                ? static_cast<std::size_t>(root_batch_cap)
                : 0U);
        std::vector<int> selected_root_valid(
            use_packed_selected_roots
                ? static_cast<std::size_t>(root_batch_cap)
                : 0U,
            1);

        const int monotone =
            options.objective_mode ==
                    ObjectiveMode::SurvivalMultiHorizonMonotone
                ? 1
                : 0;

        for (int root_offset = 0;
             root_offset < num_roots_to_evaluate;
             root_offset += root_batch_cap) {

            const int roots_in_batch = std::min(
                root_batch_cap,
                num_roots_to_evaluate - root_offset);
            const std::size_t pair_entries =
                static_cast<std::size_t>(roots_in_batch) *
                static_cast<std::size_t>(dataset.p);
            const int prefix_entries = static_cast<int>(
                static_cast<std::size_t>(roots_in_batch) *
                static_cast<std::size_t>(dataset.p) * 2ULL *
                static_cast<std::size_t>(dataset.n + 1));

            for (int i = 0; i < roots_in_batch; ++i) {
                const int root_tidx = use_packed_selected_roots
                    ? roots_to_evaluate[static_cast<std::size_t>(
                          root_offset + i)]
                    : root_offset + i;

                selected_root_tidx[static_cast<std::size_t>(i)] =
                    root_tidx;

                if (use_packed_selected_roots) {
                    selected_root_left[static_cast<std::size_t>(i)] =
                        root_left[static_cast<std::size_t>(root_tidx)];
                    selected_root_right[static_cast<std::size_t>(i)] =
                        root_right[static_cast<std::size_t>(root_tidx)];
                    selected_root_valid[static_cast<std::size_t>(i)] =
                        root_valid[static_cast<std::size_t>(root_tidx)];
                }
            }

            const SurvivalCurveAgg* batch_root_left =
                use_packed_selected_roots
                    ? selected_root_left.data()
                    : root_left.data() + root_offset;
            const SurvivalCurveAgg* batch_root_right =
                use_packed_selected_roots
                    ? selected_root_right.data()
                    : root_right.data() + root_offset;
            const int* batch_root_valid =
                use_packed_selected_roots
                    ? selected_root_valid.data()
                    : root_valid.data() + root_offset;

            check_cuda_status(
                cudaMemcpy(
                    d_selected_root_tidx,
                    selected_root_tidx.data(),
                    static_cast<std::size_t>(roots_in_batch) * sizeof(int),
                    cudaMemcpyHostToDevice),
                "cudaMemcpy selected roots survival");
            check_cuda_status(
                cudaMemcpy(
                    d_root_left,
                    batch_root_left,
                    static_cast<std::size_t>(roots_in_batch) *
                        sizeof(SurvivalCurveAgg),
                    cudaMemcpyHostToDevice),
                "cudaMemcpy root_left survival");
            check_cuda_status(
                cudaMemcpy(
                    d_root_right,
                    batch_root_right,
                    static_cast<std::size_t>(roots_in_batch) *
                        sizeof(SurvivalCurveAgg),
                    cudaMemcpyHostToDevice),
                "cudaMemcpy root_right survival");
            check_cuda_status(
                cudaMemcpy(
                    d_root_valid,
                    batch_root_valid,
                    static_cast<std::size_t>(roots_in_batch) * sizeof(int),
                    cudaMemcpyHostToDevice),
                "cudaMemcpy root_valid survival");

            const int prefix_blocks =
                (prefix_entries +
                 SURVIVAL_DEPTH2_PREFIX_BLOCK_SIZE - 1) /
                SURVIVAL_DEPTH2_PREFIX_BLOCK_SIZE;

            build_depth2_survival_prefix_contrib_selected_kernel<<<
                prefix_blocks,
                SURVIVAL_DEPTH2_PREFIX_BLOCK_SIZE>>>(
                    d_survival_z,
                    d_survival_w,
                    d_ranks,
                    d_sorted_obs,
                    dataset.n,
                    dataset.p,
                    K,
                    d_thresh_feature,
                    d_thresh_split_pos,
                    d_selected_root_tidx,
                    roots_in_batch,
                    prefix_entries,
                    d_prefix_aggs);

            check_cuda_status(
                cudaGetLastError(),
                "build_depth2_survival_prefix_contrib launch");

            segmented_scan_survival_curve_lines_kernel_depth2<<<
                roots_in_batch * dataset.p * 2,
                SURVIVAL_DEPTH2_SCAN_BLOCK_SIZE>>>(
                    d_prefix_aggs,
                    dataset.n,
                    dataset.p,
                    roots_in_batch,
                    K);

            check_cuda_status(
                cudaGetLastError(),
                "segmented_scan_survival_curve_lines launch");

            evaluate_depth2_survival_child_feature_prefix_kernel<<<
                roots_in_batch * dataset.p,
                SURVIVAL_DEPTH2_EVAL_BLOCK_SIZE>>>(
                    d_thresh_split_pos,
                    d_threshold_offsets,
                    roots_in_batch,
                    dataset.n,
                    dataset.p,
                    K,
                    d_alpha,
                    monotone,
                    lambda_eff,
                    options.min_samples_leaf,
                    options.min_weight_leaf,
                    d_root_left,
                    d_root_right,
                    d_root_valid,
                    d_prefix_aggs,
                    d_out_left_obj,
                    d_out_left_loss,
                    d_out_left_tidx,
                    d_out_right_obj,
                    d_out_right_loss,
                    d_out_right_tidx);

            check_cuda_status(
                cudaGetLastError(),
                "evaluate_depth2_survival_child_feature launch");
            check_cuda_status(
                cudaDeviceSynchronize(),
                "multi-horizon depth2 CUDA synchronize");

            check_cuda_status(
                cudaMemcpy(
                    out_left_obj.data(),
                    d_out_left_obj,
                    pair_entries * sizeof(double),
                    cudaMemcpyDeviceToHost),
                "cudaMemcpy out_left_obj survival");
            check_cuda_status(
                cudaMemcpy(
                    out_left_loss.data(),
                    d_out_left_loss,
                    pair_entries * sizeof(double),
                    cudaMemcpyDeviceToHost),
                "cudaMemcpy out_left_loss survival");
            check_cuda_status(
                cudaMemcpy(
                    out_left_tidx.data(),
                    d_out_left_tidx,
                    pair_entries * sizeof(int),
                    cudaMemcpyDeviceToHost),
                "cudaMemcpy out_left_tidx survival");
            check_cuda_status(
                cudaMemcpy(
                    out_right_obj.data(),
                    d_out_right_obj,
                    pair_entries * sizeof(double),
                    cudaMemcpyDeviceToHost),
                "cudaMemcpy out_right_obj survival");
            check_cuda_status(
                cudaMemcpy(
                    out_right_loss.data(),
                    d_out_right_loss,
                    pair_entries * sizeof(double),
                    cudaMemcpyDeviceToHost),
                "cudaMemcpy out_right_loss survival");
            check_cuda_status(
                cudaMemcpy(
                    out_right_tidx.data(),
                    d_out_right_tidx,
                    pair_entries * sizeof(int),
                    cudaMemcpyDeviceToHost),
                "cudaMemcpy out_right_tidx survival");

            for (int local_root = 0;
                 local_root < roots_in_batch;
                 ++local_root) {

                const int root_tidx = use_packed_selected_roots
                    ? selected_root_tidx[
                          static_cast<std::size_t>(local_root)]
                    : root_offset + local_root;

                if (root_valid[static_cast<std::size_t>(root_tidx)] == 0) {
                    continue;
                }

                double left_obj =
                    root_left_loss[static_cast<std::size_t>(root_tidx)];
                double left_loss = left_obj;
                int left_tidx = -1;

                double right_obj =
                    root_right_loss[static_cast<std::size_t>(root_tidx)];
                double right_loss = right_obj;
                int right_tidx = -1;

                for (int f = 0; f < dataset.p; ++f) {
                    const std::size_t idx =
                        static_cast<std::size_t>(local_root) *
                            static_cast<std::size_t>(dataset.p) +
                        static_cast<std::size_t>(f);

                    if (out_left_obj[idx] < left_obj) {
                        left_obj = out_left_obj[idx];
                        left_loss = out_left_loss[idx];
                        left_tidx = out_left_tidx[idx];
                    }

                    if (out_right_obj[idx] < right_obj) {
                        right_obj = out_right_obj[idx];
                        right_loss = out_right_loss[idx];
                        right_tidx = out_right_tidx[idx];
                    }
                }

                const double objective =
                    left_obj + right_obj + lambda_eff;
                const double loss = left_loss + right_loss;
                const int num_splits =
                    1 + (left_tidx >= 0 ? 1 : 0) +
                    (right_tidx >= 0 ? 1 : 0);

                if (options.time_block_bound_mode !=
                    TimeBlockBoundMode::None) {

                    const double root_bound =
                        root_block_lower_bound[
                            static_cast<std::size_t>(root_tidx)];
                    const double violation = root_bound - objective;

                    if (std::isfinite(violation)) {
                        search_diag.maximum_bound_validity_violation =
                            std::max(
                                search_diag.maximum_bound_validity_violation,
                                std::max(0.0, violation));
                    }

                    const double tolerance =
                        options.bound_tolerance *
                        (1.0 + std::max(
                            std::abs(root_bound),
                            std::abs(objective)));

                    if (!std::isfinite(root_bound) ||
                        root_bound > objective + tolerance) {
                        throw std::runtime_error(
                            "Invalid penalized singleton time-block "
                            "lower bound at root threshold id " +
                            std::to_string(root_tidx) +
                            ": bound=" + std::to_string(root_bound) +
                            ", exact_root_objective=" +
                            std::to_string(objective));
                    }
                }

                if (objective < best.objective) {
                    best.objective = objective;
                    best.weighted_sse = loss;
                    best.num_splits = num_splits;
                    best.root = Split{
                        threshold_grid.threshold_feature[
                            static_cast<std::size_t>(root_tidx)],
                        threshold_grid.threshold_value[
                            static_cast<std::size_t>(root_tidx)]};
                    best.left = left_tidx >= 0
                        ? Split{
                              threshold_grid.threshold_feature[
                                  static_cast<std::size_t>(left_tidx)],
                              threshold_grid.threshold_value[
                                  static_cast<std::size_t>(left_tidx)]}
                        : Split{};
                    best.right = right_tidx >= 0
                        ? Split{
                              threshold_grid.threshold_feature[
                                  static_cast<std::size_t>(right_tidx)],
                              threshold_grid.threshold_value[
                                  static_cast<std::size_t>(right_tidx)]}
                        : Split{};
                }
            }
        }

        cleanup();
    } catch (...) {
        cleanup();
        throw;
    }

    if (!warm_start_evaluated_early && warm_start.has_value()) {
        const auto ws = evaluate_warm_start_survival_depth2(
            dataset,
            threshold_grid.thresholds_by_feature,
            *warm_start,
            options.objective_mode,
            lambda_eff,
            options.min_samples_leaf,
            options.min_weight_leaf);

        if (ws.has_value()) {
            warm_diag.feasible = true;
            warm_diag.used_as_candidate = true;
            warm_diag.objective = ws->objective;

            if (ws->objective < best.objective) {
                best = *ws;
                warm_diag.improved_solution = true;
            }
        }
    }

    if (options.time_block_bound_mode ==
        TimeBlockBoundMode::Penalized) {
        search_diag.lower_bound = best.objective;
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double runtime_ms =
        std::chrono::duration_cast<
            std::chrono::duration<double, std::milli>>(t1 - t0)
            .count();

    SolveResult result = solve_subtree_survival_from_best(
        dataset,
        options,
        best,
        BackendMode::CUDA,
        runtime_ms,
        warm_diag,
        search_diag);

    result.gpu_solve_ms = runtime_ms;
    result.gpu_memory_bytes = gpu_memory_bytes;
    return result;
}

void run_survival_curve_self_tests() {
    {
        std::mt19937 rng(1729U);
        std::uniform_real_distribution<double> unit(0.0, 1.0);

        for (int rep = 0; rep < 300; ++rep) {
            const int K = 1 + static_cast<int>(rng() % 6U);
            SurvivalCurveAgg agg = zero_survival_curve_agg();
            agg.count = 5;
            double alpha[MAX_Q];
            bool active = false;

            for (int k = 0; k < K; ++k) {
                alpha[k] = 0.1 + unit(rng);
                const bool zero = (rng() % 5U) == 0U;
                agg.W[k] = zero ? 0.0 : 0.1 + 4.0 * unit(rng);
                const double mean = unit(rng);
                agg.R[k] = agg.W[k] * mean;
                agg.Q[k] = agg.R[k];
                active = active || agg.W[k] > 0.0;
            }

            if (!active) {
                agg.W[0] = 1.0;
                agg.R[0] = 0.5;
                agg.Q[0] = 0.5;
            }

            double fitted[MAX_Q];
            const double pava = survival_monotone_leaf_curve_pava(
                agg,
                K,
                alpha,
                fitted);
            const double brute = brute_force_monotone_leaf_loss(
                agg,
                K,
                alpha);

            require_test_close(pava, brute, "PAVA versus partition enumeration");

            if (!survival_curve_is_nonincreasing(fitted, K, 1e-10)) {
                throw std::runtime_error(
                    "survival self-test failed: PAVA curve is not nonincreasing");
            }
        }
    }

    {
        SurvivalCurveAgg agg = zero_survival_curve_agg();
        agg.count = 4;
        const int K = 4;
        const double alpha[K] = {1.0, 2.0, 0.5, 1.5};
        const double means[K] = {0.9, 0.7, 0.4, 0.1};

        for (int k = 0; k < K; ++k) {
            agg.W[k] = 2.0 + k;
            agg.R[k] = agg.W[k] * means[k];
            agg.Q[k] = agg.R[k];
        }

        require_test_close(
            survival_monotone_leaf_loss_pava(agg, K, alpha),
            survival_unconstrained_leaf_loss(agg, K, alpha),
            "inactive monotonicity constraint");
    }

    {
        SurvivalCurveAgg agg = zero_survival_curve_agg();
        agg.count = 2;
        agg.W[0] = 1.0;
        agg.R[0] = 0.2;
        agg.Q[0] = 0.2;
        agg.W[1] = 1.0;
        agg.R[1] = 0.8;
        agg.Q[1] = 0.8;
        const double alpha[2] = {1.0, 1.0};
        const double unc = survival_unconstrained_leaf_loss(agg, 2, alpha);
        const double mono = survival_monotone_leaf_loss_pava(agg, 2, alpha);

        if (!(mono > unc + 1e-12)) {
            throw std::runtime_error(
                "survival self-test failed: active monotonicity constraint");
        }
    }

    {
        Dataset curve{};
        curve.n = 8;
        curve.p = 2;
        curve.q = 1;
        curve.num_horizons = 1;
        curve.x = {
            0,0, 0,1, 1,0, 1,1,
            2,0, 2,1, 3,0, 3,1
        };
        curve.survival_z = {1,1,1,0,1,0,0,0};
        curve.survival_w = {1,2,0,1,1,3,1,2};
        curve.time_weights = {1.0};

        SolverOptions mono_options{};
        mono_options.depth = 2;
        mono_options.lambda = 0.15;
        mono_options.min_samples_leaf = 1;
        mono_options.min_weight_leaf = 0.0;
        mono_options.objective_mode =
            ObjectiveMode::SurvivalMultiHorizonMonotone;
        mono_options.backend = BackendMode::CPUReference;
        mono_options.survival_mode = true;

        const SolveResult mono = solve_subtree_survival_curve_cpu_reference(
            curve,
            std::nullopt,
            mono_options);

        Dataset fixed{};
        fixed.n = curve.n;
        fixed.p = curve.p;
        fixed.q = 1;
        fixed.x = curve.x;
        fixed.r = curve.survival_z;
        fixed.w = curve.survival_w;

        SolverOptions fixed_options = mono_options;
        fixed_options.objective_mode = ObjectiveMode::SpectralSSE;
        fixed_options.survival_mode = true;
        fixed_options.time_weights.clear();

        const SolveResult scalar = solve_subtree_weighted_tree_cpu_reference(
            fixed,
            std::nullopt,
            fixed_options);

        require_test_close(mono.objective, scalar.objective, "K=1 objective");
        require_test_close(
            mono.weighted_sse,
            scalar.weighted_sse,
            "K=1 leaf loss");

        if (mono.num_splits != scalar.num_splits) {
            throw std::runtime_error(
                "survival self-test failed: K=1 split count mismatch");
        }
    }

    {
        Dataset curve{};
        curve.n = 6;
        curve.p = 1;
        curve.q = 3;
        curve.num_horizons = 3;
        curve.x = {0,1,2,3,4,5};
        curve.survival_z = {
            1,1,1,
            1,1,0,
            1,1,0,
            1,0,0,
            0,0,0,
            0,0,0
        };
        const std::vector<double> common_w = {1,2,1,3,1,2};
        curve.survival_w.resize(static_cast<std::size_t>(curve.n * 3));

        for (int i = 0; i < curve.n; ++i) {
            for (int k = 0; k < 3; ++k) {
                curve.survival_w[static_cast<std::size_t>(i * 3 + k)] =
                    common_w[static_cast<std::size_t>(i)];
            }
        }

        curve.time_weights = {1.0, 1.0, 1.0};

        SolverOptions unc_options{};
        unc_options.depth = 2;
        unc_options.lambda = 0.07;
        unc_options.objective_mode =
            ObjectiveMode::SurvivalMultiHorizonUnconstrained;
        unc_options.backend = BackendMode::CPUReference;
        unc_options.survival_mode = true;

        const SolveResult unc = solve_subtree_survival_curve_cpu_reference(
            curve,
            std::nullopt,
            unc_options);

        Dataset spectral{};
        spectral.n = curve.n;
        spectral.p = curve.p;
        spectral.q = 3;
        spectral.x = curve.x;
        spectral.r = curve.survival_z;
        spectral.w = common_w;

        SolverOptions spectral_options = unc_options;
        spectral_options.objective_mode = ObjectiveMode::SpectralSSE;
        spectral_options.survival_mode = false;
        spectral_options.time_weights.clear();

        const SolveResult existing = solve_subtree_weighted_tree_cpu_reference(
            spectral,
            std::nullopt,
            spectral_options);

        require_test_close(
            unc.objective,
            existing.objective,
            "common weights versus existing multi-output SSE");
        require_test_close(
            unc.weighted_sse,
            existing.weighted_sse,
            "common weights leaf objective");
    }

    {
        Dataset d{};
        d.n = 8;
        d.p = 2;
        d.q = 3;
        d.num_horizons = 3;
        d.x = {
            0,0, 0,1, 1,0, 1,1,
            2,0, 2,1, 3,0, 3,1
        };
        d.survival_z = {
            1,1,1, 1,1,0, 1,1,0, 1,0,0,
            1,1,1, 1,0,0, 0,0,0, 0,0,0
        };
        d.survival_w.assign(static_cast<std::size_t>(d.n * d.q), 1.0);
        d.time_weights = {0.25, 0.5, 0.25};

        SolverOptions o{};
        o.depth = 2;
        o.lambda = 0.05;
        o.objective_mode = ObjectiveMode::SurvivalMultiHorizonMonotone;
        o.backend = BackendMode::CPUReference;
        o.survival_mode = true;

        Dataset prepared = ensure_survival_curve_dataset(d);
        const double brute = brute_force_depth2_survival_objective(
            prepared,
            o.objective_mode,
            effective_lambda_from_options(o),
            o.min_samples_leaf,
            o.min_weight_leaf);
        const SolveResult result = solve_subtree_survival_curve_cpu_reference(
            d,
            std::nullopt,
            o);

        require_test_close(
            result.objective,
            brute,
            "depth2 CPU versus exhaustive tree enumeration");

        const int K = result.num_horizons;
        for (int leaf = 0; leaf < result.num_leaves; ++leaf) {
            const double* curve_ptr =
                result.leaf_survival_curves.data() +
                static_cast<std::size_t>(leaf * K);

            if (!survival_curve_is_nonincreasing(curve_ptr, K, 1e-10)) {
                throw std::runtime_error(
                    "survival self-test failed: exported leaf curve violation");
            }
        }
    }
}

SolveResult solve_subtree_weighted_tree_gpu(
    const Dataset& dataset_input,
    const std::optional<WarmStartTree>& warm_start,
    const SolverOptions& options_input) {

    SolverOptions options = options_input;
    options.backend = BackendMode::CUDA;

    if (is_survival_curve_objective(options.objective_mode)) {
        throw std::invalid_argument(
            "Patch 1 implements multi-horizon survival only for "
            "--backend cpu-reference at depth 2.");
    }

    if (options.backend == BackendMode::CPUReference) {
        return solve_subtree_weighted_tree_cpu_reference(
            dataset_input,
            warm_start,
            options);
    }

    if (!std::isfinite(options.min_weight_leaf) ||
        options.min_weight_leaf < 0.0) {
        throw std::invalid_argument(
            "min_weight_leaf must be finite and >= 0.");
    }

    if (options.use_eig_pruning_lb) {
        throw std::invalid_argument(
            "--eig-pruning-lb requested, but depth2 CUDA does not yet "
            "implement certified eigenvalue lower-bound pruning.");
    }

    const auto t0 = std::chrono::steady_clock::now();

    Dataset dataset = ensure_spectral_dataset(dataset_input);

    const double lambda_eff =
        effective_lambda_from_options(options);

    const LeafAgg total_stats =
        compute_stats_all(dataset);

    if (!feasible_leaf_agg(
            total_stats,
            options.min_samples_leaf,
            options.min_weight_leaf)) {
        throw std::invalid_argument(
            "No feasible root leaf: total positive-weight mass/count is below "
            "min_samples_leaf or min_weight_leaf.");
    }

    const double no_split_sse =
        leaf_loss_from_agg(total_stats, dataset.q);

    const double no_split_objective = no_split_sse;

    const RankThresholdGrid threshold_grid =
        build_rank_threshold_grid(
            dataset,
            options.min_samples_leaf,
            candidate_threshold_cap_from_options(options));

    const int num_thresholds =
        static_cast<int>(threshold_grid.threshold_feature.size());

    SearchDiagnostics search_diag;
    search_diag.num_evaluated_roots = 0;
    search_diag.num_evaluated_subtrees = 0;
    search_diag.num_pruned_nodes = 0;

    Depth2Best best;
    best.objective = no_split_objective;
    best.weighted_sse = no_split_sse;
    best.num_splits = 0;
    best.root = Split{};
    best.left = Split{};
    best.right = Split{};

    WarmStartDiagnostics warm_diag =
        maybe_improve_with_warm_start(
            dataset,
            threshold_grid.thresholds_by_feature,
            warm_start,
            lambda_eff,
            options.min_samples_leaf,
            options.min_weight_leaf,
            &best);

    if (num_thresholds == 0) {
        const auto t1 = std::chrono::steady_clock::now();

        const double runtime_ms =
            std::chrono::duration_cast<
                std::chrono::duration<double, std::milli>>(t1 - t0)
                .count();

        return solve_subtree_from_best(
            dataset,
            options,
            best,
            BackendMode::CUDA,
            runtime_ms,
            warm_diag,
            search_diag);
    }

    const std::size_t n_size =
        static_cast<std::size_t>(dataset.n);

    const std::size_t nq_size =
        static_cast<std::size_t>(dataset.n) *
        static_cast<std::size_t>(dataset.q);

    const std::size_t np_size =
        static_cast<std::size_t>(dataset.n) *
        static_cast<std::size_t>(dataset.p);

    const std::size_t threshold_size =
        static_cast<std::size_t>(num_thresholds);

    const std::size_t w_bytes = sizeof(double) * n_size;
    const std::size_t wr_bytes = sizeof(double) * nq_size;
    const std::size_t ranks_bytes = sizeof(int) * np_size;
    const std::size_t sorted_obs_bytes = sizeof(int) * np_size;
    const std::size_t threshold_int_bytes = sizeof(int) * threshold_size;
    const std::size_t threshold_offsets_bytes =
        sizeof(int) * static_cast<std::size_t>(dataset.p + 1);

    double* d_w = nullptr;
    double* d_wr = nullptr;
    double* d_wnorm2 = nullptr;

    int* d_ranks = nullptr;
    int* d_sorted_obs = nullptr;

    int* d_thresh_feature = nullptr;
    int* d_thresh_split_pos = nullptr;
    int* d_threshold_offsets = nullptr;
    int* d_selected_root_tidx = nullptr;

    LeafAgg* d_root_left = nullptr;
    LeafAgg* d_root_right = nullptr;
    double* d_root_left_loss = nullptr;
    double* d_root_right_loss = nullptr;
    int* d_root_valid = nullptr;

    double* d_out_left_obj = nullptr;
    double* d_out_left_sse = nullptr;
    int* d_out_left_tidx = nullptr;

    double* d_out_right_obj = nullptr;
    double* d_out_right_sse = nullptr;
    int* d_out_right_tidx = nullptr;

    double* d_out_left_relaxed_obj = nullptr;
    double* d_out_right_relaxed_obj = nullptr;

    LeafAgg* d_prefix_aggs = nullptr;

    std::size_t gpu_memory_bytes = 0;

    try {
        check_cuda_status(cudaMalloc(&d_w, w_bytes), "cudaMalloc d_w");
        check_cuda_status(cudaMalloc(&d_wr, wr_bytes), "cudaMalloc d_wr");
        check_cuda_status(cudaMalloc(&d_wnorm2, w_bytes), "cudaMalloc d_wnorm2");

        check_cuda_status(cudaMalloc(&d_ranks, ranks_bytes), "cudaMalloc d_ranks");
        check_cuda_status(
            cudaMalloc(&d_sorted_obs, sorted_obs_bytes),
            "cudaMalloc d_sorted_obs");

        check_cuda_status(
            cudaMalloc(&d_thresh_feature, threshold_int_bytes),
            "cudaMalloc d_thresh_feature");

        check_cuda_status(
            cudaMalloc(&d_thresh_split_pos, threshold_int_bytes),
            "cudaMalloc d_thresh_split_pos");

        check_cuda_status(
            cudaMalloc(&d_threshold_offsets, threshold_offsets_bytes),
            "cudaMalloc d_threshold_offsets");

        check_cuda_status(
            cudaMemcpy(
                d_w,
                dataset.w.data(),
                w_bytes,
                cudaMemcpyHostToDevice),
            "cudaMemcpy d_w");

        check_cuda_status(
            cudaMemcpy(
                d_wr,
                dataset.wr.data(),
                wr_bytes,
                cudaMemcpyHostToDevice),
            "cudaMemcpy d_wr");

        check_cuda_status(
            cudaMemcpy(
                d_wnorm2,
                dataset.wnorm2.data(),
                w_bytes,
                cudaMemcpyHostToDevice),
            "cudaMemcpy d_wnorm2");

        check_cuda_status(
            cudaMemcpy(
                d_ranks,
                threshold_grid.ranks.data(),
                ranks_bytes,
                cudaMemcpyHostToDevice),
            "cudaMemcpy d_ranks");

        check_cuda_status(
            cudaMemcpy(
                d_sorted_obs,
                threshold_grid.sorted_obs.data(),
                sorted_obs_bytes,
                cudaMemcpyHostToDevice),
            "cudaMemcpy d_sorted_obs");

        check_cuda_status(
            cudaMemcpy(
                d_thresh_feature,
                threshold_grid.threshold_feature.data(),
                threshold_int_bytes,
                cudaMemcpyHostToDevice),
            "cudaMemcpy d_thresh_feature");

        check_cuda_status(
            cudaMemcpy(
                d_thresh_split_pos,
                threshold_grid.threshold_split_pos.data(),
                threshold_int_bytes,
                cudaMemcpyHostToDevice),
            "cudaMemcpy d_thresh_split_pos");

        check_cuda_status(
            cudaMemcpy(
                d_threshold_offsets,
                threshold_grid.threshold_offsets.data(),
                threshold_offsets_bytes,
                cudaMemcpyHostToDevice),
            "cudaMemcpy d_threshold_offsets");

        const int root_batch_size =
            choose_root_batch_size(
                dataset.n,
                dataset.p,
                num_thresholds,
                options.max_root_batch_size);

        const std::size_t selected_size =
            static_cast<std::size_t>(root_batch_size);

        const std::size_t selected_int_bytes =
            sizeof(int) * selected_size;

        const std::size_t root_agg_bytes =
            sizeof(LeafAgg) * selected_size;

        const std::size_t root_double_bytes =
            sizeof(double) * selected_size;

        const std::size_t root_int_bytes =
            sizeof(int) * selected_size;

        const std::size_t pair_count =
            selected_size * static_cast<std::size_t>(dataset.p);

        const std::size_t pair_double_bytes =
            sizeof(double) * pair_count;

        const std::size_t pair_int_bytes =
            sizeof(int) * pair_count;

        const std::size_t max_prefix_entries =
            selected_size *
            static_cast<std::size_t>(dataset.p) *
            static_cast<std::size_t>(2) *
            static_cast<std::size_t>(dataset.n + 1);

        if (max_prefix_entries >
            static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error(
                "Depth-2 prefix batch exceeds int indexing range. "
                "Reduce --max-root-batch-size.");
        }

        const std::size_t prefix_agg_bytes =
            sizeof(LeafAgg) * max_prefix_entries;

        check_cuda_status(
            cudaMalloc(&d_selected_root_tidx, selected_int_bytes),
            "cudaMalloc d_selected_root_tidx");

        check_cuda_status(
            cudaMalloc(&d_root_left, root_agg_bytes),
            "cudaMalloc d_root_left selected");

        check_cuda_status(
            cudaMalloc(&d_root_right, root_agg_bytes),
            "cudaMalloc d_root_right selected");

        check_cuda_status(
            cudaMalloc(&d_root_left_loss, root_double_bytes),
            "cudaMalloc d_root_left_loss selected");

        check_cuda_status(
            cudaMalloc(&d_root_right_loss, root_double_bytes),
            "cudaMalloc d_root_right_loss selected");

        check_cuda_status(
            cudaMalloc(&d_root_valid, root_int_bytes),
            "cudaMalloc d_root_valid selected");

        check_cuda_status(
            cudaMalloc(&d_out_left_obj, pair_double_bytes),
            "cudaMalloc d_out_left_obj selected");

        check_cuda_status(
            cudaMalloc(&d_out_left_sse, pair_double_bytes),
            "cudaMalloc d_out_left_sse selected");

        check_cuda_status(
            cudaMalloc(&d_out_left_tidx, pair_int_bytes),
            "cudaMalloc d_out_left_tidx selected");

        check_cuda_status(
            cudaMalloc(&d_out_right_obj, pair_double_bytes),
            "cudaMalloc d_out_right_obj selected");

        check_cuda_status(
            cudaMalloc(&d_out_right_sse, pair_double_bytes),
            "cudaMalloc d_out_right_sse selected");

        check_cuda_status(
            cudaMalloc(&d_out_right_tidx, pair_int_bytes),
            "cudaMalloc d_out_right_tidx selected");

        check_cuda_status(
            cudaMalloc(&d_out_left_relaxed_obj, pair_double_bytes),
            "cudaMalloc d_out_left_relaxed_obj selected");

        check_cuda_status(
            cudaMalloc(&d_out_right_relaxed_obj, pair_double_bytes),
            "cudaMalloc d_out_right_relaxed_obj selected");

        check_cuda_status(
            cudaMalloc(&d_prefix_aggs, prefix_agg_bytes),
            "cudaMalloc d_prefix_aggs selected");

        gpu_memory_bytes =
            w_bytes +
            wr_bytes +
            w_bytes +
            ranks_bytes +
            sorted_obs_bytes +
            threshold_int_bytes +
            threshold_int_bytes +
            threshold_offsets_bytes +
            selected_int_bytes +
            root_agg_bytes +
            root_agg_bytes +
            root_double_bytes +
            root_double_bytes +
            root_int_bytes +
            pair_double_bytes +
            pair_double_bytes +
            pair_int_bytes +
            pair_double_bytes +
            pair_double_bytes +
            pair_int_bytes +
            pair_double_bytes +
            pair_double_bytes +
            prefix_agg_bytes;

        std::vector<unsigned char> evaluated(
            static_cast<std::size_t>(num_thresholds),
            0);

        std::vector<double> relaxed_left_bound(
            static_cast<std::size_t>(num_thresholds),
            std::numeric_limits<double>::infinity());

        std::vector<double> relaxed_right_bound(
            static_cast<std::size_t>(num_thresholds),
            std::numeric_limits<double>::infinity());

        std::vector<int> h_selected(
            static_cast<std::size_t>(root_batch_size));

        std::vector<int> h_root_valid(
            static_cast<std::size_t>(root_batch_size));

        std::vector<double> h_root_left_loss(
            static_cast<std::size_t>(root_batch_size));

        std::vector<double> h_root_right_loss(
            static_cast<std::size_t>(root_batch_size));

        std::vector<double> h_left_obj(pair_count);
        std::vector<double> h_left_sse(pair_count);
        std::vector<int> h_left_tidx(pair_count);

        std::vector<double> h_right_obj(pair_count);
        std::vector<double> h_right_sse(pair_count);
        std::vector<int> h_right_tidx(pair_count);

        std::vector<double> h_left_relaxed_obj(pair_count);
        std::vector<double> h_right_relaxed_obj(pair_count);

        auto update_incumbent_from_root = [&](int root_tidx,
                                              double left_obj,
                                              double left_sse,
                                              int left_child_tidx,
                                              double right_obj,
                                              double right_sse,
                                              int right_child_tidx) {
            const int num_splits =
                1 +
                (left_child_tidx >= 0 ? 1 : 0) +
                (right_child_tidx >= 0 ? 1 : 0);

            const double sse = left_sse + right_sse;

            const double obj =
                sse + lambda_eff * static_cast<double>(num_splits);

            if (obj < best.objective) {
                best.objective = obj;
                best.weighted_sse = sse;
                best.num_splits = num_splits;

                best.root.feature =
                    threshold_grid.threshold_feature[
                        static_cast<std::size_t>(root_tidx)];

                best.root.threshold =
                    threshold_grid.threshold_value[
                        static_cast<std::size_t>(root_tidx)];

                best.left = Split{};
                best.right = Split{};

                if (left_child_tidx >= 0) {
                    best.left.feature =
                        threshold_grid.threshold_feature[
                            static_cast<std::size_t>(left_child_tidx)];

                    best.left.threshold =
                        threshold_grid.threshold_value[
                            static_cast<std::size_t>(left_child_tidx)];
                }

                if (right_child_tidx >= 0) {
                    best.right.feature =
                        threshold_grid.threshold_feature[
                            static_cast<std::size_t>(right_child_tidx)];

                    best.right.threshold =
                        threshold_grid.threshold_value[
                            static_cast<std::size_t>(right_child_tidx)];
                }
            }
        };

        auto evaluate_roots = [&](const std::vector<int>& root_ids_input) {
            if (root_ids_input.empty()) {
                return;
            }

            std::vector<int> root_ids = root_ids_input;
            std::sort(root_ids.begin(), root_ids.end());
            root_ids.erase(
                std::unique(root_ids.begin(), root_ids.end()),
                root_ids.end());

            std::vector<int> filtered;
            filtered.reserve(root_ids.size());

            for (int root_tidx : root_ids) {
                if (root_tidx < 0 || root_tidx >= num_thresholds) {
                    continue;
                }

                if (evaluated[static_cast<std::size_t>(root_tidx)] == 0) {
                    filtered.push_back(root_tidx);
                }
            }

            for (std::size_t batch_begin = 0;
                 batch_begin < filtered.size();
                 batch_begin += static_cast<std::size_t>(root_batch_size)) {

                const int selected_count =
                    static_cast<int>(
                        std::min<std::size_t>(
                            static_cast<std::size_t>(root_batch_size),
                            filtered.size() - batch_begin));

                for (int i = 0; i < selected_count; ++i) {
                    h_selected[static_cast<std::size_t>(i)] =
                        filtered[batch_begin + static_cast<std::size_t>(i)];
                }

                const std::size_t selected_bytes =
                    sizeof(int) * static_cast<std::size_t>(selected_count);

                check_cuda_status(
                    cudaMemcpy(
                        d_selected_root_tidx,
                        h_selected.data(),
                        selected_bytes,
                        cudaMemcpyHostToDevice),
                    "cudaMemcpy d_selected_root_tidx");

                compute_depth2_root_stats_selected_kernel<<<
                    selected_count,
                    DEPTH2_ROOT_BLOCK_SIZE>>>(
                    d_w,
                    d_wr,
                    d_wnorm2,
                    d_ranks,
                    dataset.n,
                    dataset.q,
                    d_thresh_feature,
                    d_thresh_split_pos,
                    d_selected_root_tidx,
                    selected_count,
                    options.min_samples_leaf,
                    options.min_weight_leaf,
                    d_root_left,
                    d_root_right,
                    d_root_left_loss,
                    d_root_right_loss,
                    d_root_valid);

                check_cuda_status(
                    cudaGetLastError(),
                    "compute_depth2_root_stats_selected_kernel launch");

                check_cuda_status(
                    cudaDeviceSynchronize(),
                    "compute_depth2_root_stats_selected_kernel synchronize");

                const int total_prefix_entries =
                    static_cast<int>(
                        static_cast<std::size_t>(selected_count) *
                        static_cast<std::size_t>(dataset.p) *
                        static_cast<std::size_t>(2) *
                        static_cast<std::size_t>(dataset.n + 1));

                const int grid_blocks =
                    ceil_div_int(
                        total_prefix_entries,
                        DEPTH2_BLOCK_SIZE);

                build_depth2_prefix_contrib_selected_kernel<<<
                    grid_blocks,
                    DEPTH2_BLOCK_SIZE>>>(
                    d_w,
                    d_wr,
                    d_wnorm2,
                    d_ranks,
                    d_sorted_obs,
                    dataset.n,
                    dataset.p,
                    dataset.q,
                    d_thresh_feature,
                    d_thresh_split_pos,
                    d_selected_root_tidx,
                    selected_count,
                    total_prefix_entries,
                    d_prefix_aggs);

                check_cuda_status(
                    cudaGetLastError(),
                    "build_depth2_prefix_contrib_selected_kernel launch");

                check_cuda_status(
                    cudaDeviceSynchronize(),
                    "build_depth2_prefix_contrib_selected_kernel synchronize");

                thrust_segmented_scan_prefix_aggs(
                    nullptr,
                    d_prefix_aggs,
                    total_prefix_entries,
                    dataset.n,
                    dataset.p,
                    selected_count,
                    dataset.q);

                const int batch_jobs =
                    selected_count * dataset.p;

                evaluate_depth2_child_feature_prefix_selected_kernel<<<
                    batch_jobs,
                    DEPTH2_BLOCK_SIZE>>>(
                    d_thresh_split_pos,
                    d_threshold_offsets,
                    d_selected_root_tidx,
                    selected_count,
                    dataset.n,
                    dataset.p,
                    dataset.q,
                    lambda_eff,
                    options.min_samples_leaf,
                    options.min_weight_leaf,
                    d_root_left,
                    d_root_right,
                    d_root_valid,
                    d_prefix_aggs,
                    d_out_left_obj,
                    d_out_left_sse,
                    d_out_left_tidx,
                    d_out_right_obj,
                    d_out_right_sse,
                    d_out_right_tidx,
                    d_out_left_relaxed_obj,
                    d_out_right_relaxed_obj);

                check_cuda_status(
                    cudaGetLastError(),
                    "evaluate_depth2_child_feature_prefix_selected_kernel launch");

                check_cuda_status(
                    cudaDeviceSynchronize(),
                    "evaluate_depth2_child_feature_prefix_selected_kernel synchronize");

                const std::size_t selected_root_bytes =
                    sizeof(int) * static_cast<std::size_t>(selected_count);

                const std::size_t selected_double_bytes =
                    sizeof(double) * static_cast<std::size_t>(selected_count);

                const std::size_t selected_pair_count =
                    static_cast<std::size_t>(selected_count) *
                    static_cast<std::size_t>(dataset.p);

                const std::size_t selected_pair_double_bytes =
                    sizeof(double) * selected_pair_count;

                const std::size_t selected_pair_int_bytes =
                    sizeof(int) * selected_pair_count;

                check_cuda_status(
                    cudaMemcpy(
                        h_root_valid.data(),
                        d_root_valid,
                        selected_root_bytes,
                        cudaMemcpyDeviceToHost),
                    "cudaMemcpy h_root_valid selected");

                check_cuda_status(
                    cudaMemcpy(
                        h_root_left_loss.data(),
                        d_root_left_loss,
                        selected_double_bytes,
                        cudaMemcpyDeviceToHost),
                    "cudaMemcpy h_root_left_loss selected");

                check_cuda_status(
                    cudaMemcpy(
                        h_root_right_loss.data(),
                        d_root_right_loss,
                        selected_double_bytes,
                        cudaMemcpyDeviceToHost),
                    "cudaMemcpy h_root_right_loss selected");

                check_cuda_status(
                    cudaMemcpy(
                        h_left_obj.data(),
                        d_out_left_obj,
                        selected_pair_double_bytes,
                        cudaMemcpyDeviceToHost),
                    "cudaMemcpy h_left_obj selected");

                check_cuda_status(
                    cudaMemcpy(
                        h_left_sse.data(),
                        d_out_left_sse,
                        selected_pair_double_bytes,
                        cudaMemcpyDeviceToHost),
                    "cudaMemcpy h_left_sse selected");

                check_cuda_status(
                    cudaMemcpy(
                        h_left_tidx.data(),
                        d_out_left_tidx,
                        selected_pair_int_bytes,
                        cudaMemcpyDeviceToHost),
                    "cudaMemcpy h_left_tidx selected");

                check_cuda_status(
                    cudaMemcpy(
                        h_right_obj.data(),
                        d_out_right_obj,
                        selected_pair_double_bytes,
                        cudaMemcpyDeviceToHost),
                    "cudaMemcpy h_right_obj selected");

                check_cuda_status(
                    cudaMemcpy(
                        h_right_sse.data(),
                        d_out_right_sse,
                        selected_pair_double_bytes,
                        cudaMemcpyDeviceToHost),
                    "cudaMemcpy h_right_sse selected");

                check_cuda_status(
                    cudaMemcpy(
                        h_right_tidx.data(),
                        d_out_right_tidx,
                        selected_pair_int_bytes,
                        cudaMemcpyDeviceToHost),
                    "cudaMemcpy h_right_tidx selected");

                check_cuda_status(
                    cudaMemcpy(
                        h_left_relaxed_obj.data(),
                        d_out_left_relaxed_obj,
                        selected_pair_double_bytes,
                        cudaMemcpyDeviceToHost),
                    "cudaMemcpy h_left_relaxed_obj selected");

                check_cuda_status(
                    cudaMemcpy(
                        h_right_relaxed_obj.data(),
                        d_out_right_relaxed_obj,
                        selected_pair_double_bytes,
                        cudaMemcpyDeviceToHost),
                    "cudaMemcpy h_right_relaxed_obj selected");

                for (int local_root = 0;
                     local_root < selected_count;
                     ++local_root) {

                    const int root_tidx =
                        h_selected[static_cast<std::size_t>(local_root)];

                    evaluated[static_cast<std::size_t>(root_tidx)] = 1;
                    ++search_diag.num_evaluated_roots;
                    search_diag.num_evaluated_subtrees += 2 * dataset.p;

                    if (h_root_valid[static_cast<std::size_t>(local_root)] == 0) {
                        continue;
                    }

                    double best_left_obj =
                        h_root_left_loss[static_cast<std::size_t>(local_root)];

                    double best_left_sse = best_left_obj;
                    int best_left_tidx = -1;

                    double best_right_obj =
                        h_root_right_loss[static_cast<std::size_t>(local_root)];

                    double best_right_sse = best_right_obj;
                    int best_right_tidx = -1;

                    double best_left_relaxed = best_left_obj;
                    double best_right_relaxed = best_right_obj;

                    for (int child_feature = 0;
                         child_feature < dataset.p;
                         ++child_feature) {

                        const std::size_t idx =
                            static_cast<std::size_t>(local_root) *
                                static_cast<std::size_t>(dataset.p) +
                            static_cast<std::size_t>(child_feature);

                        if (h_left_obj[idx] < best_left_obj) {
                            best_left_obj = h_left_obj[idx];
                            best_left_sse = h_left_sse[idx];
                            best_left_tidx = h_left_tidx[idx];
                        }

                        if (h_right_obj[idx] < best_right_obj) {
                            best_right_obj = h_right_obj[idx];
                            best_right_sse = h_right_sse[idx];
                            best_right_tidx = h_right_tidx[idx];
                        }

                        if (h_left_relaxed_obj[idx] < best_left_relaxed) {
                            best_left_relaxed = h_left_relaxed_obj[idx];
                        }

                        if (h_right_relaxed_obj[idx] < best_right_relaxed) {
                            best_right_relaxed = h_right_relaxed_obj[idx];
                        }
                    }

                    relaxed_left_bound[static_cast<std::size_t>(root_tidx)] =
                        best_left_relaxed;

                    relaxed_right_bound[static_cast<std::size_t>(root_tidx)] =
                        best_right_relaxed;

                    update_incumbent_from_root(
                        root_tidx,
                        best_left_obj,
                        best_left_sse,
                        best_left_tidx,
                        best_right_obj,
                        best_right_sse,
                        best_right_tidx);
                }
            }
        };

        std::vector<std::pair<int, int>> frontier;
        std::vector<int> initial_roots;

        for (int f = 0; f < dataset.p; ++f) {
            const int begin =
                threshold_grid.threshold_offsets[
                    static_cast<std::size_t>(f)];

            const int end =
                threshold_grid.threshold_offsets[
                    static_cast<std::size_t>(f + 1)];

            if (begin >= end) {
                continue;
            }

            const int lo = begin;
            const int hi = end - 1;

            initial_roots.push_back(lo);

            if (hi != lo) {
                initial_roots.push_back(hi);
            }

            frontier.emplace_back(lo, hi);
        }

        evaluate_roots(initial_roots);

        const double prune_eps =
            1e-12 * std::max(1.0, std::abs(best.objective));

        while (!frontier.empty()) {
            std::vector<std::pair<int, int>> active;
            std::vector<int> mids_to_eval;

            active.reserve(frontier.size());
            mids_to_eval.reserve(frontier.size());

            for (const auto& interval : frontier) {
                const int lo = interval.first;
                const int hi = interval.second;

                if (lo >= hi) {
                    continue;
                }

                const bool endpoints_ready =
                    evaluated[static_cast<std::size_t>(lo)] != 0 &&
                    evaluated[static_cast<std::size_t>(hi)] != 0;

                if (!endpoints_ready) {
                    throw std::runtime_error(
                        "Internal error: interval endpoint not evaluated.");
                }

                const double interval_lb =
                    lambda_eff +
                    relaxed_left_bound[static_cast<std::size_t>(lo)] +
                    relaxed_right_bound[static_cast<std::size_t>(hi)];

                if (interval_lb >= best.objective + prune_eps) {
                    search_diag.num_pruned_nodes += hi - lo + 1;
                    continue;
                }

                if (hi - lo <= 1) {
                    continue;
                }

                const int mid = lo + (hi - lo) / 2;

                if (evaluated[static_cast<std::size_t>(mid)] == 0) {
                    mids_to_eval.push_back(mid);
                }

                active.emplace_back(lo, hi);
            }

            if (active.empty()) {
                break;
            }

            evaluate_roots(mids_to_eval);

            std::vector<std::pair<int, int>> next_frontier;
            next_frontier.reserve(active.size() * 2);

            for (const auto& interval : active) {
                const int lo = interval.first;
                const int hi = interval.second;
                const int mid = lo + (hi - lo) / 2;

                if (mid > lo) {
                    next_frontier.emplace_back(lo, mid);
                }

                if (hi > mid) {
                    next_frontier.emplace_back(mid, hi);
                }
            }

            frontier.swap(next_frontier);
        }

        cudaFree(d_w);
        cudaFree(d_wr);
        cudaFree(d_wnorm2);
        cudaFree(d_ranks);
        cudaFree(d_sorted_obs);
        cudaFree(d_thresh_feature);
        cudaFree(d_thresh_split_pos);
        cudaFree(d_threshold_offsets);
        cudaFree(d_selected_root_tidx);
        cudaFree(d_root_left);
        cudaFree(d_root_right);
        cudaFree(d_root_left_loss);
        cudaFree(d_root_right_loss);
        cudaFree(d_root_valid);
        cudaFree(d_out_left_obj);
        cudaFree(d_out_left_sse);
        cudaFree(d_out_left_tidx);
        cudaFree(d_out_right_obj);
        cudaFree(d_out_right_sse);
        cudaFree(d_out_right_tidx);
        cudaFree(d_out_left_relaxed_obj);
        cudaFree(d_out_right_relaxed_obj);
        cudaFree(d_prefix_aggs);

        d_w = nullptr;
        d_wr = nullptr;
        d_wnorm2 = nullptr;
        d_ranks = nullptr;
        d_sorted_obs = nullptr;
        d_thresh_feature = nullptr;
        d_thresh_split_pos = nullptr;
        d_threshold_offsets = nullptr;
        d_selected_root_tidx = nullptr;
        d_root_left = nullptr;
        d_root_right = nullptr;
        d_root_left_loss = nullptr;
        d_root_right_loss = nullptr;
        d_root_valid = nullptr;
        d_out_left_obj = nullptr;
        d_out_left_sse = nullptr;
        d_out_left_tidx = nullptr;
        d_out_right_obj = nullptr;
        d_out_right_sse = nullptr;
        d_out_right_tidx = nullptr;
        d_out_left_relaxed_obj = nullptr;
        d_out_right_relaxed_obj = nullptr;
        d_prefix_aggs = nullptr;

        const auto t1 = std::chrono::steady_clock::now();

        const double runtime_ms =
            std::chrono::duration_cast<
                std::chrono::duration<double, std::milli>>(t1 - t0)
                .count();

        SolveResult result =
            solve_subtree_from_best(
                dataset,
                options,
                best,
                BackendMode::CUDA,
                runtime_ms,
                warm_diag,
                search_diag);

        result.gpu_memory_bytes = gpu_memory_bytes;

        return result;

    } catch (...) {
        if (d_w) cudaFree(d_w);
        if (d_wr) cudaFree(d_wr);
        if (d_wnorm2) cudaFree(d_wnorm2);
        if (d_ranks) cudaFree(d_ranks);
        if (d_sorted_obs) cudaFree(d_sorted_obs);
        if (d_thresh_feature) cudaFree(d_thresh_feature);
        if (d_thresh_split_pos) cudaFree(d_thresh_split_pos);
        if (d_threshold_offsets) cudaFree(d_threshold_offsets);
        if (d_selected_root_tidx) cudaFree(d_selected_root_tidx);
        if (d_root_left) cudaFree(d_root_left);
        if (d_root_right) cudaFree(d_root_right);
        if (d_root_left_loss) cudaFree(d_root_left_loss);
        if (d_root_right_loss) cudaFree(d_root_right_loss);
        if (d_root_valid) cudaFree(d_root_valid);
        if (d_out_left_obj) cudaFree(d_out_left_obj);
        if (d_out_left_sse) cudaFree(d_out_left_sse);
        if (d_out_left_tidx) cudaFree(d_out_left_tidx);
        if (d_out_right_obj) cudaFree(d_out_right_obj);
        if (d_out_right_sse) cudaFree(d_out_right_sse);
        if (d_out_right_tidx) cudaFree(d_out_right_tidx);
        if (d_out_left_relaxed_obj) cudaFree(d_out_left_relaxed_obj);
        if (d_out_right_relaxed_obj) cudaFree(d_out_right_relaxed_obj);
        if (d_prefix_aggs) cudaFree(d_prefix_aggs);
        throw;
    }
}

SolveResult solve_subtree_regression_gpu(
    const Dataset& dataset_input,
    const std::optional<WarmStartTree>& warm_start,
    double lambda,
    int min_samples_leaf,
    double min_weight_leaf) {

    Dataset dataset = dataset_input;

    if (dataset.y.empty()) {
        throw std::invalid_argument(
            "Legacy regression path requires dataset.y.");
    }

    dataset.q = 1;
    dataset.r.assign(dataset.y.begin(), dataset.y.end());

    if (dataset.w.empty()) {
        dataset.w.assign(static_cast<std::size_t>(dataset.n), 1.0);
    }

    dataset.legacy_scalar_target = true;

    dataset.wr.clear();
    dataset.wnorm2.clear();

    SolverOptions options{};
    options.lambda = lambda;
    options.min_samples_leaf = min_samples_leaf;
    options.min_weight_leaf = min_weight_leaf;
    options.mode = SolveMode::Exact;
    options.objective_mode = ObjectiveMode::Regression;
    options.backend = BackendMode::CUDA;
    options.ncut_corrected = false;
    options.use_eig_pruning_lb = false;

    return solve_subtree_weighted_tree_gpu(
        dataset,
        warm_start,
        options);
}

}

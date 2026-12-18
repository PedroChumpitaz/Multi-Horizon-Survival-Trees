#include "solver.h"
#include "leaf_statistics.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace survtree {

namespace {

static constexpr int DEPTH3_BLOCK_SIZE = 32;
static constexpr int DEPTH3_PREFIX_BLOCK_SIZE = 128;
static constexpr int DEPTH3_CHILD_TILE_SIZE = 4096;
static constexpr int DEPTH3_CUDA3_BLOCK = 256;
static constexpr int DEPTH3_CUDA3_TILE_SIZE = 512;

#ifndef DEPTH3_USE_RELAXED_H2_BOUND
#define DEPTH3_USE_RELAXED_H2_BOUND 1
#endif

static constexpr bool DEPTH3_USE_RELAXED_H2_BOUND_FLAG =
    (DEPTH3_USE_RELAXED_H2_BOUND != 0);

#ifndef DEPTH3_SCOUT_ROOTS
#define DEPTH3_SCOUT_ROOTS 0
#endif

#ifndef DEPTH3_SCOUT_PER_FEATURE
#define DEPTH3_SCOUT_PER_FEATURE 0
#endif

inline void check_cuda_status(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(what) + ": " + cudaGetErrorString(status));
    }
}

template <typename T>
inline void cuda_malloc_checked(T** ptr, std::size_t bytes, const char* what) {
    check_cuda_status(cudaMalloc(reinterpret_cast<void**>(ptr), bytes), what);
}

__host__ __device__
inline bool rank_goes_left(
    const int* __restrict__ ranks,
    int n,
    int obs,
    int feature,
    int split_pos) {

    return ranks[feature * n + obs] < split_pos;
}

__device__ inline void add_ordered_position_to_leaf_agg(
    LeafAgg* agg,
    int pos,
    int sweep_feature,
    int n,
    int p,
    int q,
    const double* __restrict__ ord_w,
    const double* __restrict__ ord_wr,
    const double* __restrict__ ord_wnorm2) {

    const std::size_t scalar_idx =
        static_cast<std::size_t>(sweep_feature) *
            static_cast<std::size_t>(n) +
        static_cast<std::size_t>(pos);

    agg->count += 1;
    agg->m += ord_w[scalar_idx];
    agg->Q += ord_wnorm2[scalar_idx];

    for (int a = 0; a < q; ++a) {
        const std::size_t wr_idx =
            (static_cast<std::size_t>(a) *
                 static_cast<std::size_t>(p) +
             static_cast<std::size_t>(sweep_feature)) *
                static_cast<std::size_t>(n) +
            static_cast<std::size_t>(pos);

        agg->s[a] += ord_wr[wr_idx];
    }
}

__device__ inline void add_ordered_cached_scalar_to_leaf_agg(
    LeafAgg* agg,
    int pos,
    int sweep_feature,
    int n,
    int p,
    int q,
    double cached_w,
    double cached_wnorm2,
    const double* __restrict__ ord_wr) {

    agg->count += 1;
    agg->m += cached_w;
    agg->Q += cached_wnorm2;

    for (int a = 0; a < q; ++a) {
        const std::size_t wr_idx =
            (static_cast<std::size_t>(a) *
                 static_cast<std::size_t>(p) +
             static_cast<std::size_t>(sweep_feature)) *
                static_cast<std::size_t>(n) +
            static_cast<std::size_t>(pos);

        agg->s[a] += ord_wr[wr_idx];
    }
}

__device__ inline void add_ordered_cached_scalar_q5_to_leaf_agg(
    LeafAgg* agg,
    double cached_w,
    double cached_wnorm2,
    double wr0,
    double wr1,
    double wr2,
    double wr3,
    double wr4) {

    agg->count += 1;
    agg->m += cached_w;
    agg->Q += cached_wnorm2;
    agg->s[0] += wr0;
    agg->s[1] += wr1;
    agg->s[2] += wr2;
    agg->s[3] += wr3;
    agg->s[4] += wr4;
}

__device__ inline std::size_t depth3_child_prefix_index(
    int local_root,
    int root_side,
    int child_feature,
    int pos,
    int n,
    int p) {

    return (((static_cast<std::size_t>(local_root) * 2ULL +
              static_cast<std::size_t>(root_side)) *
                 static_cast<std::size_t>(p) +
             static_cast<std::size_t>(child_feature)) *
                static_cast<std::size_t>(n) +
            static_cast<std::size_t>(pos));
}

__device__ inline void write_depth3_prefix_leafagg(
    std::size_t idx,
    const LeafAgg& agg,
    int q,
    int* __restrict__ pfx_count,
    double* __restrict__ pfx_m,
    double* __restrict__ pfx_Q,
    double* __restrict__ pfx_s) {

    pfx_count[idx] = agg.count;
    pfx_m[idx] = agg.m;
    pfx_Q[idx] = agg.Q;

    const std::size_t s_base = idx * static_cast<std::size_t>(q);
    for (int a = 0; a < q; ++a) {
        pfx_s[s_base + static_cast<std::size_t>(a)] = agg.s[a];
    }
}

__device__ inline LeafAgg read_depth3_prefix_leafagg(
    std::size_t idx,
    int q,
    const int* __restrict__ pfx_count,
    const double* __restrict__ pfx_m,
    const double* __restrict__ pfx_Q,
    const double* __restrict__ pfx_s) {

    LeafAgg agg = zero_leaf_agg();
    agg.count = pfx_count[idx];
    agg.m = pfx_m[idx];
    agg.Q = pfx_Q[idx];

    const std::size_t s_base = idx * static_cast<std::size_t>(q);
    for (int a = 0; a < q; ++a) {
        agg.s[a] = pfx_s[s_base + static_cast<std::size_t>(a)];
    }

    return agg;
}

__global__ void build_ordered_spectral_arrays_kernel(
    int n,
    int p,
    int q,
    const int* __restrict__ sorted_obs,
    const int* __restrict__ ranks,
    const double* __restrict__ w,
    const double* __restrict__ wr,
    const double* __restrict__ wnorm2,
    int* __restrict__ ord_ranks,
    double* __restrict__ ord_w,
    double* __restrict__ ord_wr,
    double* __restrict__ ord_wnorm2) {

    const int sweep_feature = static_cast<int>(blockIdx.x);
    const int pos =
        static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) +
        static_cast<int>(threadIdx.x);

    if (sweep_feature >= p || pos >= n) {
        return;
    }

    const int obs = sorted_obs[sweep_feature * n + pos];
    const std::size_t scalar_idx =
        static_cast<std::size_t>(sweep_feature) *
            static_cast<std::size_t>(n) +
        static_cast<std::size_t>(pos);

    ord_w[scalar_idx] = w[obs];
    ord_wnorm2[scalar_idx] = wnorm2[obs];

    for (int a = 0; a < q; ++a) {
        const std::size_t out_idx =
            (static_cast<std::size_t>(a) *
                 static_cast<std::size_t>(p) +
             static_cast<std::size_t>(sweep_feature)) *
                static_cast<std::size_t>(n) +
            static_cast<std::size_t>(pos);

        ord_wr[out_idx] = wr[static_cast<std::size_t>(obs) *
                                 static_cast<std::size_t>(q) +
                             static_cast<std::size_t>(a)];
    }

    for (int test_feature = 0; test_feature < p; ++test_feature) {
        const std::size_t rank_idx =
            (static_cast<std::size_t>(test_feature) *
                 static_cast<std::size_t>(p) +
             static_cast<std::size_t>(sweep_feature)) *
                static_cast<std::size_t>(n) +
            static_cast<std::size_t>(pos);

        ord_ranks[rank_idx] = ranks[test_feature * n + obs];
    }
}

__device__ inline bool obs_in_root_side(
    const int* __restrict__ ranks,
    int n,
    int obs,
    int root_feature,
    int root_split_pos,
    int root_side) {

    const bool left =
        rank_goes_left(ranks, n, obs, root_feature, root_split_pos);

    return root_side == 0 ? left : !left;
}

[[maybe_unused]] __device__ inline bool obs_in_child_node(
    const int* __restrict__ ranks,
    int n,
    int obs,
    int root_feature,
    int root_split_pos,
    int root_side,
    int child_feature,
    int child_split_pos,
    int child_node_side) {

    if (!obs_in_root_side(
            ranks,
            n,
            obs,
            root_feature,
            root_split_pos,
            root_side)) {
        return false;
    }

    const bool child_left =
        rank_goes_left(ranks, n, obs, child_feature, child_split_pos);

    return child_node_side == 0 ? child_left : !child_left;
}

__device__ inline void reduce_leafagg_pair_block(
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

__device__ inline void reduce_best_block(
    double* s_obj,
    double* s_sse,
    int* s_splits,
    int* s_tidx) {

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const int other = threadIdx.x + stride;

            if (s_obj[other] < s_obj[threadIdx.x]) {
                s_obj[threadIdx.x] = s_obj[other];
                s_sse[threadIdx.x] = s_sse[other];
                s_splits[threadIdx.x] = s_splits[other];
                s_tidx[threadIdx.x] = s_tidx[other];
            }
        }

        __syncthreads();
    }
}

__device__ inline void inclusive_scan_leafagg_block(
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

__global__ void build_depth3_child_prefix_selected_kernel(
    int n,
    int p,
    int q,
    const int* __restrict__ selected_root_tidx,
    int roots_in_batch,
    const int* __restrict__ thresh_feature,
    const int* __restrict__ thresh_split_pos,
    int num_thresholds,
    const int* __restrict__ root_valid,
    const int* __restrict__ ord_ranks,
    const double* __restrict__ ord_w,
    const double* __restrict__ ord_wr,
    const double* __restrict__ ord_wnorm2,
    int* __restrict__ child_pfx_count,
    double* __restrict__ child_pfx_m,
    double* __restrict__ child_pfx_Q,
    double* __restrict__ child_pfx_s) {

    const int combo = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    const int child_feature = combo % p;
    int tmp = combo / p;
    const int root_side = tmp & 1;
    const int local_root = tmp >> 1;

    if (local_root >= roots_in_batch || child_feature < 0 || child_feature >= p) {
        return;
    }

    const int root_tidx = selected_root_tidx[local_root];
    if (root_tidx < 0 || root_tidx >= num_thresholds || root_valid[root_tidx] == 0) {
        return;
    }

    const int root_feature = thresh_feature[root_tidx];
    const int root_split_pos = thresh_split_pos[root_tidx];

    const std::size_t ord_root_rank_base =
        (static_cast<std::size_t>(root_feature) *
             static_cast<std::size_t>(p) +
         static_cast<std::size_t>(child_feature)) *
        static_cast<std::size_t>(n);

    const int chunk = (n + blockDim.x - 1) / blockDim.x;
    const int start = tid * chunk;
    const int end = min(start + chunk, n);

    LeafAgg running = zero_leaf_agg();

    for (int pos = start; pos < end; ++pos) {
        const int root_rank = ord_ranks[
            ord_root_rank_base + static_cast<std::size_t>(pos)];

        const bool in_root =
            root_side == 0
                ? (root_rank < root_split_pos)
                : (root_rank >= root_split_pos);

        if (in_root) {
            add_ordered_position_to_leaf_agg(
                &running,
                pos,
                child_feature,
                n,
                p,
                q,
                ord_w,
                ord_wr,
                ord_wnorm2);
        }

        const std::size_t pfx_idx =
            depth3_child_prefix_index(
                local_root,
                root_side,
                child_feature,
                pos,
                n,
                p);

        write_depth3_prefix_leafagg(
            pfx_idx,
            running,
            q,
            child_pfx_count,
            child_pfx_m,
            child_pfx_Q,
            child_pfx_s);
    }

    __shared__ LeafAgg s_chunk[DEPTH3_PREFIX_BLOCK_SIZE];

    s_chunk[tid] = running;

    __syncthreads();

    if (tid == 0) {
        LeafAgg acc = zero_leaf_agg();

        for (int t = 0; t < blockDim.x; ++t) {
            const LeafAgg old = s_chunk[t];
            s_chunk[t] = acc;
            acc = add_leaf_aggs(acc, old, q);
        }
    }

    __syncthreads();

    const LeafAgg offset = s_chunk[tid];

    if (offset.count != 0 || offset.m != 0.0 || offset.Q != 0.0) {
        for (int pos = start; pos < end; ++pos) {
            const std::size_t pfx_idx =
                depth3_child_prefix_index(
                    local_root,
                    root_side,
                    child_feature,
                    pos,
                    n,
                    p);

            LeafAgg current =
                read_depth3_prefix_leafagg(
                    pfx_idx,
                    q,
                    child_pfx_count,
                    child_pfx_m,
                    child_pfx_Q,
                    child_pfx_s);

            current = add_leaf_aggs(offset, current, q);

            write_depth3_prefix_leafagg(
                pfx_idx,
                current,
                q,
                child_pfx_count,
                child_pfx_m,
                child_pfx_Q,
                child_pfx_s);
        }
    }
}

__global__ void compute_depth3_root_stats_kernel(
    const double* __restrict__ w,
    const double* __restrict__ wr,
    const double* __restrict__ wnorm2,
    const int* __restrict__ ranks,
    int n,
    int q,
    const int* __restrict__ thresh_feature,
    const int* __restrict__ thresh_split_pos,
    int num_thresholds,
    const int* __restrict__ selected_root_tidx,
    int min_samples_leaf,
    double min_weight_leaf,
    double* __restrict__ root_left_loss,
    double* __restrict__ root_right_loss,
    int* __restrict__ root_valid) {

    const int local_root = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int root_tidx =
        selected_root_tidx != nullptr
            ? selected_root_tidx[local_root]
            : local_root;

    __shared__ LeafAgg s_left[DEPTH3_BLOCK_SIZE];
    __shared__ LeafAgg s_right[DEPTH3_BLOCK_SIZE];

    if (root_tidx < 0 || root_tidx >= num_thresholds) {
        return;
    }

    const int root_feature = thresh_feature[root_tidx];
    const int root_split_pos = thresh_split_pos[root_tidx];

    LeafAgg local_left = zero_leaf_agg();
    LeafAgg local_right = zero_leaf_agg();

    for (int obs = tid; obs < n; obs += blockDim.x) {
        if (rank_goes_left(ranks, n, obs, root_feature, root_split_pos)) {
            add_observation_to_leaf_agg(&local_left, obs, q, w, wr, wnorm2);
        } else {
            add_observation_to_leaf_agg(&local_right, obs, q, w, wr, wnorm2);
        }
    }

    s_left[tid] = local_left;
    s_right[tid] = local_right;

    __syncthreads();

    reduce_leafagg_pair_block(s_left, s_right, q);

    if (tid == 0) {
        const LeafAgg left = s_left[0];
        const LeafAgg right = s_right[0];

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

[[maybe_unused]] __global__ void evaluate_depth3_node_grandfeature_kernel(
    const int* __restrict__ split_pos_to_tidx,
    const int* __restrict__ ord_ranks,
    const double* __restrict__ ord_w,
    const double* __restrict__ ord_wr,
    const double* __restrict__ ord_wnorm2,
    const int* __restrict__ child_pfx_count,
    const double* __restrict__ child_pfx_m,
    const double* __restrict__ child_pfx_Q,
    const double* __restrict__ child_pfx_s,
    int n,
    int p,
    int q,
    const int* __restrict__ thresh_feature,
    const int* __restrict__ thresh_split_pos,
    int num_thresholds,
    int root_start,
    const int* __restrict__ selected_root_tidx,
    int roots_in_batch,
    double lambda_eff,
    int min_samples_leaf,
    double min_weight_leaf,
    const int* __restrict__ root_valid,
    double* __restrict__ feature_node_obj,
    double* __restrict__ feature_node_sse,
    int* __restrict__ feature_node_splits,
    int* __restrict__ feature_node_grand_tidx,
    double* __restrict__ feature_node_relaxed_obj) {

    const int job = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    const int grand_feature = job % p;

    int tmp = job / p;
    const int node_side = tmp & 1;

    tmp >>= 1;
    const int child_tidx = tmp % num_thresholds;

    tmp /= num_thresholds;
    const int root_side = tmp & 1;
    const int local_root = tmp >> 1;

    const int root_tidx =
        selected_root_tidx != nullptr
            ? selected_root_tidx[local_root]
            : root_start + local_root;

    __shared__ LeafAgg s_left[DEPTH3_BLOCK_SIZE];
    __shared__ LeafAgg s_carry;

    if (local_root >= roots_in_batch ||
        root_tidx < 0 ||
        root_tidx >= num_thresholds ||
        child_tidx < 0 ||
        child_tidx >= num_thresholds ||
        grand_feature < 0 ||
        grand_feature >= p) {
        return;
    }

    const std::size_t out_idx = static_cast<std::size_t>(job);

    if (root_valid[root_tidx] == 0) {
        if (tid == 0) {
            feature_node_obj[out_idx] = INFINITY;
            feature_node_sse[out_idx] = INFINITY;
            feature_node_splits[out_idx] = 0;
            feature_node_grand_tidx[out_idx] = -1;
            feature_node_relaxed_obj[out_idx] = INFINITY;
        }
        return;
    }

    const int root_feature = thresh_feature[root_tidx];
    const int root_split_pos = thresh_split_pos[root_tidx];

    const int child_feature = thresh_feature[child_tidx];
    const int child_split_pos = thresh_split_pos[child_tidx];

    const std::size_t child_prefix_base =
        depth3_child_prefix_index(
            local_root,
            root_side,
            child_feature,
            0,
            n,
            p);

    LeafAgg child_total = zero_leaf_agg();
    LeafAgg child_left = zero_leaf_agg();

    if (n > 0) {
        child_total =
            read_depth3_prefix_leafagg(
                child_prefix_base + static_cast<std::size_t>(n - 1),
                q,
                child_pfx_count,
                child_pfx_m,
                child_pfx_Q,
                child_pfx_s);

        if (child_split_pos > 0) {
            child_left =
                read_depth3_prefix_leafagg(
                    child_prefix_base +
                        static_cast<std::size_t>(child_split_pos - 1),
                    q,
                    child_pfx_count,
                    child_pfx_m,
                    child_pfx_Q,
                    child_pfx_s);
        }
    }

    const LeafAgg child_right = sub_leaf_aggs(child_total, child_left, q);

    const bool exact_child_feasible =
        feasible_leaf_agg(child_left, min_samples_leaf, min_weight_leaf) &&
        feasible_leaf_agg(child_right, min_samples_leaf, min_weight_leaf);

    const LeafAgg node_total =
        node_side == 0 ? child_left : child_right;

    const double node_loss = leaf_loss_from_agg(node_total, q);

    double best_obj = INFINITY;
    double best_sse = INFINITY;
    int best_splits = 0;
    int best_tidx = -1;

    double relaxed_best_obj = INFINITY;

    if (node_total.count <= 0) {
        relaxed_best_obj = 0.0;
    } else if (finite_double(node_loss)) {
        relaxed_best_obj = node_loss;
    }

    if (exact_child_feasible && finite_double(node_loss)) {
        best_obj = node_loss;
        best_sse = node_loss;
        best_splits = 0;
        best_tidx = -1;
    }

    const std::size_t ord_root_rank_base =
        (static_cast<std::size_t>(root_feature) *
             static_cast<std::size_t>(p) +
         static_cast<std::size_t>(grand_feature)) *
        static_cast<std::size_t>(n);

    const std::size_t ord_child_rank_base =
        (static_cast<std::size_t>(child_feature) *
             static_cast<std::size_t>(p) +
         static_cast<std::size_t>(grand_feature)) *
        static_cast<std::size_t>(n);

    if (tid == 0) {
        s_carry = zero_leaf_agg();
    }

    __syncthreads();

    for (int tile_start = 0; tile_start < n; tile_start += blockDim.x) {
        const int remaining = n - tile_start;
        const int active = remaining < blockDim.x ? remaining : blockDim.x;
        const int pos = tile_start + tid;

        LeafAgg contrib = zero_leaf_agg();

        if (tid < active) {
            const int root_rank = ord_ranks[
                ord_root_rank_base + static_cast<std::size_t>(pos)];

            const bool in_root =
                root_side == 0
                    ? (root_rank < root_split_pos)
                    : (root_rank >= root_split_pos);

            if (in_root) {
                const int child_rank = ord_ranks[
                    ord_child_rank_base + static_cast<std::size_t>(pos)];

                const bool in_node =
                    node_side == 0
                        ? (child_rank < child_split_pos)
                        : (child_rank >= child_split_pos);

                if (in_node) {
                    add_ordered_position_to_leaf_agg(
                        &contrib,
                        pos,
                        grand_feature,
                        n,
                        p,
                        q,
                        ord_w,
                        ord_wr,
                        ord_wnorm2);
                }
            }
        }

        s_left[tid] = contrib;

        __syncthreads();

        inclusive_scan_leafagg_block(s_left, q);

        if (tid < active) {
            const LeafAgg left_part =
                add_leaf_aggs(s_carry, s_left[tid], q);

            const int split_pos = pos + 1;
            const int grand_tidx =
                split_pos_to_tidx[grand_feature * (n + 1) + split_pos];

            if (grand_tidx >= 0) {
                const LeafAgg right_part =
                    sub_leaf_aggs(node_total, left_part, q);

                if (feasible_leaf_agg(left_part, 1) &&
                    feasible_leaf_agg(right_part, 1)) {

                    const double relaxed_sse =
                        leaf_loss_from_agg(left_part, q) +
                        leaf_loss_from_agg(right_part, q);

                    const double relaxed_obj = relaxed_sse + lambda_eff;

                    if (relaxed_obj < relaxed_best_obj) {
                        relaxed_best_obj = relaxed_obj;
                    }
                }

                if (exact_child_feasible &&
                    feasible_leaf_agg(left_part, min_samples_leaf, min_weight_leaf) &&
                    feasible_leaf_agg(right_part, min_samples_leaf, min_weight_leaf)) {

                    const double sse =
                        leaf_loss_from_agg(left_part, q) +
                        leaf_loss_from_agg(right_part, q);

                    const double obj = sse + lambda_eff;

                    if (obj < best_obj) {
                        best_obj = obj;
                        best_sse = sse;
                        best_splits = 1;
                        best_tidx = grand_tidx;
                    }
                }
            }
        }

        __syncthreads();

        if (tid == active - 1) {
            s_carry = add_leaf_aggs(s_carry, s_left[tid], q);
        }

        __syncthreads();
    }

    __shared__ double s_obj[DEPTH3_BLOCK_SIZE];
    __shared__ double s_sse[DEPTH3_BLOCK_SIZE];
    __shared__ int s_splits[DEPTH3_BLOCK_SIZE];
    __shared__ int s_tidx[DEPTH3_BLOCK_SIZE];
    __shared__ double s_relaxed_obj[DEPTH3_BLOCK_SIZE];

    s_obj[tid] = best_obj;
    s_sse[tid] = best_sse;
    s_splits[tid] = best_splits;
    s_tidx[tid] = best_tidx;
    s_relaxed_obj[tid] = relaxed_best_obj;

    __syncthreads();

    reduce_best_block(s_obj, s_sse, s_splits, s_tidx);

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const int other = tid + stride;

            if (s_relaxed_obj[other] < s_relaxed_obj[tid]) {
                s_relaxed_obj[tid] = s_relaxed_obj[other];
            }
        }

        __syncthreads();
    }

    if (tid == 0) {
        feature_node_obj[out_idx] = s_obj[0];
        feature_node_sse[out_idx] = s_sse[0];
        feature_node_splits[out_idx] = s_splits[0];
        feature_node_grand_tidx[out_idx] = s_tidx[0];
        feature_node_relaxed_obj[out_idx] = s_relaxed_obj[0];
    }
}

[[maybe_unused]] __global__ void evaluate_depth3_node_grandfeature_tiled_kernel(
    const int* __restrict__ split_pos_to_tidx,
    const int* __restrict__ ord_ranks,
    const double* __restrict__ ord_w,
    const double* __restrict__ ord_wr,
    const double* __restrict__ ord_wnorm2,
    const int* __restrict__ child_pfx_count,
    const double* __restrict__ child_pfx_m,
    const double* __restrict__ child_pfx_Q,
    const double* __restrict__ child_pfx_s,
    int n,
    int p,
    int q,
    const int* __restrict__ thresh_feature,
    const int* __restrict__ thresh_split_pos,
    int num_thresholds,
    int child_start,
    int child_count,
    int root_start,
    const int* __restrict__ selected_root_tidx,
    int roots_in_batch,
    double lambda_eff,
    int min_samples_leaf,
    double min_weight_leaf,
    const int* __restrict__ root_valid,
    double* __restrict__ feature_node_obj,
    double* __restrict__ feature_node_sse,
    int* __restrict__ feature_node_splits,
    int* __restrict__ feature_node_grand_tidx,
    double* __restrict__ feature_node_relaxed_obj) {

    const int job = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    const int grand_feature = job % p;

    int tmp = job / p;
    const int node_side = tmp & 1;

    tmp >>= 1;
    const int local_child_tidx = tmp % child_count;
    const int child_tidx = child_start + local_child_tidx;

    tmp /= child_count;
    const int root_side = tmp & 1;
    const int local_root = tmp >> 1;

    const int root_tidx =
        selected_root_tidx != nullptr
            ? selected_root_tidx[local_root]
            : root_start + local_root;

    __shared__ LeafAgg s_left[DEPTH3_BLOCK_SIZE];
    __shared__ LeafAgg s_carry;

    if (local_root >= roots_in_batch ||
        root_tidx < 0 ||
        root_tidx >= num_thresholds ||
        child_tidx < 0 ||
        child_tidx >= num_thresholds ||
        grand_feature < 0 ||
        grand_feature >= p) {
        return;
    }

    const std::size_t out_idx = static_cast<std::size_t>(job);

    if (root_valid[root_tidx] == 0) {
        if (tid == 0) {
            feature_node_obj[out_idx] = INFINITY;
            feature_node_sse[out_idx] = INFINITY;
            feature_node_splits[out_idx] = 0;
            feature_node_grand_tidx[out_idx] = -1;
            feature_node_relaxed_obj[out_idx] = INFINITY;
        }
        return;
    }

    const int root_feature = thresh_feature[root_tidx];
    const int root_split_pos = thresh_split_pos[root_tidx];

    const int child_feature = thresh_feature[child_tidx];
    const int child_split_pos = thresh_split_pos[child_tidx];

    const std::size_t child_prefix_base =
        depth3_child_prefix_index(
            local_root,
            root_side,
            child_feature,
            0,
            n,
            p);

    LeafAgg child_total = zero_leaf_agg();
    LeafAgg child_left = zero_leaf_agg();

    if (n > 0) {
        child_total =
            read_depth3_prefix_leafagg(
                child_prefix_base + static_cast<std::size_t>(n - 1),
                q,
                child_pfx_count,
                child_pfx_m,
                child_pfx_Q,
                child_pfx_s);

        if (child_split_pos > 0) {
            child_left =
                read_depth3_prefix_leafagg(
                    child_prefix_base +
                        static_cast<std::size_t>(child_split_pos - 1),
                    q,
                    child_pfx_count,
                    child_pfx_m,
                    child_pfx_Q,
                    child_pfx_s);
        }
    }

    const LeafAgg child_right = sub_leaf_aggs(child_total, child_left, q);

    const bool exact_child_feasible =
        feasible_leaf_agg(child_left, min_samples_leaf, min_weight_leaf) &&
        feasible_leaf_agg(child_right, min_samples_leaf, min_weight_leaf);

    const LeafAgg node_total =
        node_side == 0 ? child_left : child_right;

    const double node_loss = leaf_loss_from_agg(node_total, q);

    double best_obj = INFINITY;
    double best_sse = INFINITY;
    int best_splits = 0;
    int best_tidx = -1;

    double relaxed_best_obj = INFINITY;

    if (node_total.count <= 0) {
        relaxed_best_obj = 0.0;
    } else if (finite_double(node_loss)) {
        relaxed_best_obj = node_loss;
    }

    if (exact_child_feasible && finite_double(node_loss)) {
        best_obj = node_loss;
        best_sse = node_loss;
        best_splits = 0;
        best_tidx = -1;
    }

    const std::size_t ord_root_rank_base =
        (static_cast<std::size_t>(root_feature) *
             static_cast<std::size_t>(p) +
         static_cast<std::size_t>(grand_feature)) *
        static_cast<std::size_t>(n);

    const std::size_t ord_child_rank_base =
        (static_cast<std::size_t>(child_feature) *
             static_cast<std::size_t>(p) +
         static_cast<std::size_t>(grand_feature)) *
        static_cast<std::size_t>(n);

    if (tid == 0) {
        s_carry = zero_leaf_agg();
    }

    __syncthreads();

    for (int tile_start = 0; tile_start < n; tile_start += blockDim.x) {
        const int remaining = n - tile_start;
        const int active = remaining < blockDim.x ? remaining : blockDim.x;
        const int pos = tile_start + tid;

        LeafAgg contrib = zero_leaf_agg();

        if (tid < active) {
            const int root_rank = ord_ranks[
                ord_root_rank_base + static_cast<std::size_t>(pos)];

            const bool in_root =
                root_side == 0
                    ? (root_rank < root_split_pos)
                    : (root_rank >= root_split_pos);

            if (in_root) {
                const int child_rank = ord_ranks[
                    ord_child_rank_base + static_cast<std::size_t>(pos)];

                const bool in_node =
                    node_side == 0
                        ? (child_rank < child_split_pos)
                        : (child_rank >= child_split_pos);

                if (in_node) {
                    add_ordered_position_to_leaf_agg(
                        &contrib,
                        pos,
                        grand_feature,
                        n,
                        p,
                        q,
                        ord_w,
                        ord_wr,
                        ord_wnorm2);
                }
            }
        }

        s_left[tid] = contrib;

        __syncthreads();

        inclusive_scan_leafagg_block(s_left, q);

        if (tid < active) {
            const LeafAgg left_part =
                add_leaf_aggs(s_carry, s_left[tid], q);

            const int split_pos = pos + 1;
            const int grand_tidx =
                split_pos_to_tidx[grand_feature * (n + 1) + split_pos];

            if (grand_tidx >= 0) {
                const LeafAgg right_part =
                    sub_leaf_aggs(node_total, left_part, q);

                if (feasible_leaf_agg(left_part, 1) &&
                    feasible_leaf_agg(right_part, 1)) {

                    const double relaxed_sse =
                        leaf_loss_from_agg(left_part, q) +
                        leaf_loss_from_agg(right_part, q);

                    const double relaxed_obj = relaxed_sse + lambda_eff;

                    if (relaxed_obj < relaxed_best_obj) {
                        relaxed_best_obj = relaxed_obj;
                    }
                }

                if (exact_child_feasible &&
                    feasible_leaf_agg(left_part, min_samples_leaf, min_weight_leaf) &&
                    feasible_leaf_agg(right_part, min_samples_leaf, min_weight_leaf)) {

                    const double sse =
                        leaf_loss_from_agg(left_part, q) +
                        leaf_loss_from_agg(right_part, q);

                    const double obj = sse + lambda_eff;

                    if (obj < best_obj) {
                        best_obj = obj;
                        best_sse = sse;
                        best_splits = 1;
                        best_tidx = grand_tidx;
                    }
                }
            }
        }

        __syncthreads();

        if (tid == active - 1) {
            s_carry = add_leaf_aggs(s_carry, s_left[tid], q);
        }

        __syncthreads();
    }

    __shared__ double s_obj[DEPTH3_BLOCK_SIZE];
    __shared__ double s_sse[DEPTH3_BLOCK_SIZE];
    __shared__ int s_splits[DEPTH3_BLOCK_SIZE];
    __shared__ int s_tidx[DEPTH3_BLOCK_SIZE];
    __shared__ double s_relaxed_obj[DEPTH3_BLOCK_SIZE];

    s_obj[tid] = best_obj;
    s_sse[tid] = best_sse;
    s_splits[tid] = best_splits;
    s_tidx[tid] = best_tidx;
    s_relaxed_obj[tid] = relaxed_best_obj;

    __syncthreads();

    reduce_best_block(s_obj, s_sse, s_splits, s_tidx);

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const int other = tid + stride;

            if (s_relaxed_obj[other] < s_relaxed_obj[tid]) {
                s_relaxed_obj[tid] = s_relaxed_obj[other];
            }
        }

        __syncthreads();
    }

    if (tid == 0) {
        feature_node_obj[out_idx] = s_obj[0];
        feature_node_sse[out_idx] = s_sse[0];
        feature_node_splits[out_idx] = s_splits[0];
        feature_node_grand_tidx[out_idx] = s_tidx[0];
        feature_node_relaxed_obj[out_idx] = s_relaxed_obj[0];
    }
}

__global__ void score_nested_subtrees_kernel(
    const int* __restrict__ threshold_offsets,
    const int* __restrict__ ord_ranks,
    const double* __restrict__ ord_w,
    const double* __restrict__ ord_wr,
    const double* __restrict__ ord_wnorm2,
    const int* __restrict__ child_pfx_count,
    const double* __restrict__ child_pfx_m,
    const double* __restrict__ child_pfx_Q,
    const double* __restrict__ child_pfx_s,
    int n,
    int p,
    int q,
    const int* __restrict__ thresh_feature,
    const int* __restrict__ thresh_split_pos,
    int num_thresholds,
    const int* __restrict__ selected_root_tidx,
    int roots_in_batch,
    double lambda_eff,
    int min_samples_leaf,
    double min_weight_leaf,
    const int* __restrict__ root_valid,
    double* __restrict__ out_obj,
    double* __restrict__ out_sse,
    int* __restrict__ out_splits,
    int* __restrict__ out_child_tidx,
    int* __restrict__ out_left_grand_tidx,
    int* __restrict__ out_right_grand_tidx,
    double* __restrict__ out_relaxed_obj) {

    const int child_feature = static_cast<int>(blockIdx.x);
    const int root_side = static_cast<int>(blockIdx.y);
    const int local_root = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);

    const std::size_t out_idx =
        (static_cast<std::size_t>(local_root) * 2ULL +
         static_cast<std::size_t>(root_side)) *
            static_cast<std::size_t>(p) +
        static_cast<std::size_t>(child_feature);

    if (local_root >= roots_in_batch ||
        root_side >= 2 ||
        child_feature >= p) {
        return;
    }

    if (tid == 0) {
        out_obj[out_idx] = INFINITY;
        out_sse[out_idx] = INFINITY;
        out_splits[out_idx] = 0;
        out_child_tidx[out_idx] = -1;
        out_left_grand_tidx[out_idx] = -1;
        out_right_grand_tidx[out_idx] = -1;
        out_relaxed_obj[out_idx] = INFINITY;
    }

    const int root_tidx =
        selected_root_tidx != nullptr
            ? selected_root_tidx[local_root]
            : local_root;

    if (root_tidx < 0 ||
        root_tidx >= num_thresholds ||
        root_valid[root_tidx] == 0) {
        return;
    }

    const int child_begin = threshold_offsets[child_feature];
    const int child_end = threshold_offsets[child_feature + 1];
    if (child_begin >= child_end) {
        return;
    }

    const int root_feature = thresh_feature[root_tidx];
    const int root_split_pos = thresh_split_pos[root_tidx];

    const std::size_t child_prefix_base =
        depth3_child_prefix_index(
            local_root,
            root_side,
            child_feature,
            0,
            n,
            p);

    LeafAgg child_total = zero_leaf_agg();
    if (n > 0) {
        child_total =
            read_depth3_prefix_leafagg(
                child_prefix_base + static_cast<std::size_t>(n - 1),
                q,
                child_pfx_count,
                child_pfx_m,
                child_pfx_Q,
                child_pfx_s);
    }

    double thread_best_obj = INFINITY;
    double thread_best_sse = INFINITY;
    int thread_best_splits = 0;
    int thread_best_child_tidx = -1;
    int thread_best_left_grand_tidx = -1;
    int thread_best_right_grand_tidx = -1;
    double thread_best_relaxed_obj = INFINITY;

    __shared__ int s_root_rank[DEPTH3_CUDA3_TILE_SIZE];
    __shared__ int s_child_rank[DEPTH3_CUDA3_TILE_SIZE];
    __shared__ double s_w[DEPTH3_CUDA3_TILE_SIZE];
    __shared__ double s_wnorm2[DEPTH3_CUDA3_TILE_SIZE];
    __shared__ double s_wr0[DEPTH3_CUDA3_TILE_SIZE];
    __shared__ double s_wr1[DEPTH3_CUDA3_TILE_SIZE];
    __shared__ double s_wr2[DEPTH3_CUDA3_TILE_SIZE];
    __shared__ double s_wr3[DEPTH3_CUDA3_TILE_SIZE];
    __shared__ double s_wr4[DEPTH3_CUDA3_TILE_SIZE];

    for (int child_base = child_begin;
         child_base < child_end;
         child_base += DEPTH3_CUDA3_BLOCK) {

        const int child_tidx = child_base + tid;
        const bool valid_child_tidx = child_tidx < child_end;
        const int child_split_pos =
            valid_child_tidx ? thresh_split_pos[child_tidx] : 0;

        LeafAgg child_left = zero_leaf_agg();
        if (valid_child_tidx && child_split_pos > 0 && n > 0) {
            child_left =
                read_depth3_prefix_leafagg(
                    child_prefix_base +
                        static_cast<std::size_t>(child_split_pos - 1),
                    q,
                    child_pfx_count,
                    child_pfx_m,
                    child_pfx_Q,
                    child_pfx_s);
        }

        const LeafAgg child_right =
            sub_leaf_aggs(child_total, child_left, q);

        const bool exact_child_feasible =
            valid_child_tidx &&
            feasible_leaf_agg(child_left, min_samples_leaf, min_weight_leaf) &&
            feasible_leaf_agg(child_right, min_samples_leaf, min_weight_leaf);

        double best_left_obj = INFINITY;
        double best_left_sse = INFINITY;
        int best_left_splits = 0;
        int best_left_grand_tidx = -1;

        double best_right_obj = INFINITY;
        double best_right_sse = INFINITY;
        int best_right_splits = 0;
        int best_right_grand_tidx = -1;

        double relaxed_left_obj =
            DEPTH3_USE_RELAXED_H2_BOUND_FLAG ? INFINITY : 0.0;
        double relaxed_right_obj =
            DEPTH3_USE_RELAXED_H2_BOUND_FLAG ? INFINITY : 0.0;

        const bool left_can_relaxed_split =
            DEPTH3_USE_RELAXED_H2_BOUND_FLAG && child_left.count >= 2;
        const bool right_can_relaxed_split =
            DEPTH3_USE_RELAXED_H2_BOUND_FLAG && child_right.count >= 2;

        const double child_left_loss = leaf_loss_from_agg(child_left, q);
        const double child_right_loss = leaf_loss_from_agg(child_right, q);

        if constexpr (DEPTH3_USE_RELAXED_H2_BOUND_FLAG) {
            if (child_left.count <= 0) {
                relaxed_left_obj = 0.0;
            } else if (finite_double(child_left_loss)) {
                relaxed_left_obj = child_left_loss;
            }

            if (child_right.count <= 0) {
                relaxed_right_obj = 0.0;
            } else if (finite_double(child_right_loss)) {
                relaxed_right_obj = child_right_loss;
            }
        }

        if (exact_child_feasible && finite_double(child_left_loss)) {
            best_left_obj = child_left_loss;
            best_left_sse = child_left_loss;
            best_left_splits = 0;
            best_left_grand_tidx = -1;
        }

        if (exact_child_feasible && finite_double(child_right_loss)) {
            best_right_obj = child_right_loss;
            best_right_sse = child_right_loss;
            best_right_splits = 0;
            best_right_grand_tidx = -1;
        }

        const bool scan_left_node = exact_child_feasible || left_can_relaxed_split;
        const bool scan_right_node = exact_child_feasible || right_can_relaxed_split;
        const bool scan_any_node = scan_left_node || scan_right_node;

        const int block_has_scan =
            __syncthreads_or(valid_child_tidx && scan_any_node);

        if (block_has_scan != 0) {
            for (int grand_feature = 0;
                 grand_feature < p;
                 ++grand_feature) {

            const int grand_begin = threshold_offsets[grand_feature];
            const int grand_end = threshold_offsets[grand_feature + 1];
            if (grand_begin >= grand_end) {
                continue;
            }

            const std::size_t ord_root_rank_base =
                (static_cast<std::size_t>(root_feature) *
                     static_cast<std::size_t>(p) +
                 static_cast<std::size_t>(grand_feature)) *
                static_cast<std::size_t>(n);

            const std::size_t ord_child_rank_base =
                (static_cast<std::size_t>(child_feature) *
                     static_cast<std::size_t>(p) +
                 static_cast<std::size_t>(grand_feature)) *
                static_cast<std::size_t>(n);

            const std::size_t ord_scalar_base =
                static_cast<std::size_t>(grand_feature) *
                static_cast<std::size_t>(n);

            LeafAgg left_prefix = zero_leaf_agg();
            LeafAgg right_prefix = zero_leaf_agg();

            int grand_tidx = grand_begin;
            int next_split_pos = thresh_split_pos[grand_tidx];

            for (int tile_start = 0;
                 tile_start < n;
                 tile_start += DEPTH3_CUDA3_TILE_SIZE) {

                const int tile_count =
                    min(DEPTH3_CUDA3_TILE_SIZE, n - tile_start);

                for (int i = tid;
                     i < tile_count;
                     i += DEPTH3_CUDA3_BLOCK) {

                    const int pos = tile_start + i;
                    s_root_rank[i] =
                        ord_ranks[ord_root_rank_base +
                                  static_cast<std::size_t>(pos)];
                    s_child_rank[i] =
                        ord_ranks[ord_child_rank_base +
                                  static_cast<std::size_t>(pos)];
                    s_w[i] =
                        ord_w[ord_scalar_base +
                              static_cast<std::size_t>(pos)];
                    s_wnorm2[i] =
                        ord_wnorm2[ord_scalar_base +
                                   static_cast<std::size_t>(pos)];

                    if (q == 5) {
                        s_wr0[i] =
                            ord_wr[(0ULL * static_cast<std::size_t>(p) +
                                    static_cast<std::size_t>(grand_feature)) *
                                       static_cast<std::size_t>(n) +
                                   static_cast<std::size_t>(pos)];
                        s_wr1[i] =
                            ord_wr[(1ULL * static_cast<std::size_t>(p) +
                                    static_cast<std::size_t>(grand_feature)) *
                                       static_cast<std::size_t>(n) +
                                   static_cast<std::size_t>(pos)];
                        s_wr2[i] =
                            ord_wr[(2ULL * static_cast<std::size_t>(p) +
                                    static_cast<std::size_t>(grand_feature)) *
                                       static_cast<std::size_t>(n) +
                                   static_cast<std::size_t>(pos)];
                        s_wr3[i] =
                            ord_wr[(3ULL * static_cast<std::size_t>(p) +
                                    static_cast<std::size_t>(grand_feature)) *
                                       static_cast<std::size_t>(n) +
                                   static_cast<std::size_t>(pos)];
                        s_wr4[i] =
                            ord_wr[(4ULL * static_cast<std::size_t>(p) +
                                    static_cast<std::size_t>(grand_feature)) *
                                       static_cast<std::size_t>(n) +
                                   static_cast<std::size_t>(pos)];
                    }
                }

                __syncthreads();

                if (valid_child_tidx && scan_any_node) {
                    for (int i = 0;
                         i < tile_count;
                         ++i) {

                        const int pos = tile_start + i;

                        const bool in_root =
                            root_side == 0
                                ? (s_root_rank[i] < root_split_pos)
                                : (s_root_rank[i] >= root_split_pos);

                        if (in_root) {
                            const bool goes_left =
                                s_child_rank[i] < child_split_pos;

                            if (goes_left && scan_left_node) {
                                if (q == 5) {
                                    add_ordered_cached_scalar_q5_to_leaf_agg(
                                        &left_prefix,
                                        s_w[i],
                                        s_wnorm2[i],
                                        s_wr0[i],
                                        s_wr1[i],
                                        s_wr2[i],
                                        s_wr3[i],
                                        s_wr4[i]);
                                } else {
                                    add_ordered_cached_scalar_to_leaf_agg(
                                        &left_prefix,
                                        pos,
                                        grand_feature,
                                        n,
                                        p,
                                        q,
                                        s_w[i],
                                        s_wnorm2[i],
                                        ord_wr);
                                }
                            } else if (!goes_left && scan_right_node) {
                                if (q == 5) {
                                    add_ordered_cached_scalar_q5_to_leaf_agg(
                                        &right_prefix,
                                        s_w[i],
                                        s_wnorm2[i],
                                        s_wr0[i],
                                        s_wr1[i],
                                        s_wr2[i],
                                        s_wr3[i],
                                        s_wr4[i]);
                                } else {
                                    add_ordered_cached_scalar_to_leaf_agg(
                                        &right_prefix,
                                        pos,
                                        grand_feature,
                                        n,
                                        p,
                                        q,
                                        s_w[i],
                                        s_wnorm2[i],
                                        ord_wr);
                                }
                            }
                        }

                        if (grand_tidx < grand_end &&
                            pos + 1 == next_split_pos) {

                            if (scan_left_node) {
                                const LeafAgg left_suffix =
                                    sub_leaf_aggs(child_left, left_prefix, q);

                                if constexpr (DEPTH3_USE_RELAXED_H2_BOUND_FLAG) {
                                    if (left_can_relaxed_split &&
                                        feasible_leaf_agg(left_prefix, 1) &&
                                        feasible_leaf_agg(left_suffix, 1)) {

                                        const double relaxed_sse =
                                            leaf_loss_from_agg(left_prefix, q) +
                                            leaf_loss_from_agg(left_suffix, q);
                                        const double relaxed_obj =
                                            relaxed_sse + lambda_eff;

                                        if (relaxed_obj < relaxed_left_obj) {
                                            relaxed_left_obj = relaxed_obj;
                                        }
                                    }
                                }

                                if (exact_child_feasible &&
                                    feasible_leaf_agg(left_prefix, min_samples_leaf, min_weight_leaf) &&
                                    feasible_leaf_agg(left_suffix, min_samples_leaf, min_weight_leaf)) {

                                    const double sse =
                                        leaf_loss_from_agg(left_prefix, q) +
                                        leaf_loss_from_agg(left_suffix, q);
                                    const double obj = sse + lambda_eff;

                                    if (obj < best_left_obj) {
                                        best_left_obj = obj;
                                        best_left_sse = sse;
                                        best_left_splits = 1;
                                        best_left_grand_tidx = grand_tidx;
                                    }
                                }
                            }

                            if (scan_right_node) {
                                const LeafAgg right_suffix =
                                    sub_leaf_aggs(child_right, right_prefix, q);

                                if constexpr (DEPTH3_USE_RELAXED_H2_BOUND_FLAG) {
                                    if (right_can_relaxed_split &&
                                        feasible_leaf_agg(right_prefix, 1) &&
                                        feasible_leaf_agg(right_suffix, 1)) {

                                        const double relaxed_sse =
                                            leaf_loss_from_agg(right_prefix, q) +
                                            leaf_loss_from_agg(right_suffix, q);
                                        const double relaxed_obj =
                                            relaxed_sse + lambda_eff;

                                        if (relaxed_obj < relaxed_right_obj) {
                                            relaxed_right_obj = relaxed_obj;
                                        }
                                    }
                                }

                                if (exact_child_feasible &&
                                    feasible_leaf_agg(right_prefix, min_samples_leaf, min_weight_leaf) &&
                                    feasible_leaf_agg(right_suffix, min_samples_leaf, min_weight_leaf)) {

                                    const double sse =
                                        leaf_loss_from_agg(right_prefix, q) +
                                        leaf_loss_from_agg(right_suffix, q);
                                    const double obj = sse + lambda_eff;

                                    if (obj < best_right_obj) {
                                        best_right_obj = obj;
                                        best_right_sse = sse;
                                        best_right_splits = 1;
                                        best_right_grand_tidx = grand_tidx;
                                    }
                                }
                            }

                            ++grand_tidx;
                            next_split_pos =
                                grand_tidx < grand_end
                                    ? thresh_split_pos[grand_tidx]
                                    : n + 1;
                        }
                    }
                }

                __syncthreads();
            }
        }

        }

        if (valid_child_tidx) {
            if constexpr (DEPTH3_USE_RELAXED_H2_BOUND_FLAG) {
                if (finite_double(relaxed_left_obj) &&
                    finite_double(relaxed_right_obj)) {

                    const double relaxed_total =
                        relaxed_left_obj + relaxed_right_obj + lambda_eff;

                    if (relaxed_total < thread_best_relaxed_obj) {
                        thread_best_relaxed_obj = relaxed_total;
                    }
                }
            } else {
                thread_best_relaxed_obj = 0.0;
            }
        }

        if (exact_child_feasible &&
            finite_double(best_left_obj) &&
            finite_double(best_right_obj)) {

            const double total_obj =
                best_left_obj + best_right_obj + lambda_eff;
            const double total_sse =
                best_left_sse + best_right_sse;
            const int total_splits =
                1 + best_left_splits + best_right_splits;

            if (total_obj < thread_best_obj) {
                thread_best_obj = total_obj;
                thread_best_sse = total_sse;
                thread_best_splits = total_splits;
                thread_best_child_tidx = child_tidx;
                thread_best_left_grand_tidx = best_left_grand_tidx;
                thread_best_right_grand_tidx = best_right_grand_tidx;
            }
        }
    }

    __shared__ double s_obj[DEPTH3_CUDA3_BLOCK];
    __shared__ double s_sse[DEPTH3_CUDA3_BLOCK];
    __shared__ int s_splits[DEPTH3_CUDA3_BLOCK];
    __shared__ int s_child_tidx[DEPTH3_CUDA3_BLOCK];
    __shared__ int s_left_grand_tidx[DEPTH3_CUDA3_BLOCK];
    __shared__ int s_right_grand_tidx[DEPTH3_CUDA3_BLOCK];
    __shared__ double s_relaxed_obj[DEPTH3_CUDA3_BLOCK];

    s_obj[tid] = thread_best_obj;
    s_sse[tid] = thread_best_sse;
    s_splits[tid] = thread_best_splits;
    s_child_tidx[tid] = thread_best_child_tidx;
    s_left_grand_tidx[tid] = thread_best_left_grand_tidx;
    s_right_grand_tidx[tid] = thread_best_right_grand_tidx;
    s_relaxed_obj[tid] = thread_best_relaxed_obj;

    __syncthreads();

    for (int stride = DEPTH3_CUDA3_BLOCK / 2;
         stride > 0;
         stride >>= 1) {

        if (tid < stride) {
            const int other = tid + stride;

            if (s_obj[other] < s_obj[tid]) {
                s_obj[tid] = s_obj[other];
                s_sse[tid] = s_sse[other];
                s_splits[tid] = s_splits[other];
                s_child_tidx[tid] = s_child_tidx[other];
                s_left_grand_tidx[tid] = s_left_grand_tidx[other];
                s_right_grand_tidx[tid] = s_right_grand_tidx[other];
            }

            if (s_relaxed_obj[other] < s_relaxed_obj[tid]) {
                s_relaxed_obj[tid] = s_relaxed_obj[other];
            }
        }

        __syncthreads();
    }

    if (tid == 0) {
        out_obj[out_idx] = s_obj[0];
        out_sse[out_idx] = s_sse[0];
        out_splits[out_idx] = s_splits[0];
        out_child_tidx[out_idx] = s_child_tidx[0];
        out_left_grand_tidx[out_idx] = s_left_grand_tidx[0];
        out_right_grand_tidx[out_idx] = s_right_grand_tidx[0];
        out_relaxed_obj[out_idx] = s_relaxed_obj[0];
    }
}

[[maybe_unused]] __global__ void reduce_depth3_node_best_kernel(
    int p,
    int node_jobs,
    const double* __restrict__ feature_node_obj,
    const double* __restrict__ feature_node_sse,
    const int* __restrict__ feature_node_splits,
    const int* __restrict__ feature_node_grand_tidx,
    const double* __restrict__ feature_node_relaxed_obj,
    double* __restrict__ node_obj,
    double* __restrict__ node_sse,
    int* __restrict__ node_splits,
    int* __restrict__ node_grand_tidx,
    double* __restrict__ node_relaxed_obj) {

    const int node_job = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ double s_obj[DEPTH3_BLOCK_SIZE];
    __shared__ double s_sse[DEPTH3_BLOCK_SIZE];
    __shared__ int s_splits[DEPTH3_BLOCK_SIZE];
    __shared__ int s_tidx[DEPTH3_BLOCK_SIZE];
    __shared__ double s_relaxed_obj[DEPTH3_BLOCK_SIZE];

    double best_obj = INFINITY;
    double best_sse = INFINITY;
    int best_splits = 0;
    int best_tidx = -1;
    double best_relaxed_obj = INFINITY;

    if (node_job < node_jobs) {
        for (int f = tid; f < p; f += blockDim.x) {
            const std::size_t idx =
                static_cast<std::size_t>(node_job) *
                    static_cast<std::size_t>(p) +
                static_cast<std::size_t>(f);

            if (feature_node_obj[idx] < best_obj) {
                best_obj = feature_node_obj[idx];
                best_sse = feature_node_sse[idx];
                best_splits = feature_node_splits[idx];
                best_tidx = feature_node_grand_tidx[idx];
            }

            if (feature_node_relaxed_obj[idx] < best_relaxed_obj) {
                best_relaxed_obj = feature_node_relaxed_obj[idx];
            }
        }
    }

    s_obj[tid] = best_obj;
    s_sse[tid] = best_sse;
    s_splits[tid] = best_splits;
    s_tidx[tid] = best_tidx;
    s_relaxed_obj[tid] = best_relaxed_obj;

    __syncthreads();

    reduce_best_block(s_obj, s_sse, s_splits, s_tidx);

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const int other = tid + stride;

            if (s_relaxed_obj[other] < s_relaxed_obj[tid]) {
                s_relaxed_obj[tid] = s_relaxed_obj[other];
            }
        }

        __syncthreads();
    }

    if (tid == 0 && node_job < node_jobs) {
        node_obj[node_job] = s_obj[0];
        node_sse[node_job] = s_sse[0];
        node_splits[node_job] = s_splits[0];
        node_grand_tidx[node_job] = s_tidx[0];
        node_relaxed_obj[node_job] = s_relaxed_obj[0];
    }
}

[[maybe_unused]] __global__ void combine_depth3_subtree_candidates_kernel(
    int subtree_jobs,
    int num_thresholds,
    double lambda_eff,
    const double* __restrict__ node_obj,
    const double* __restrict__ node_sse,
    const int* __restrict__ node_splits,
    const int* __restrict__ node_grand_tidx,
    const double* __restrict__ node_relaxed_obj,
    double* __restrict__ out_obj,
    double* __restrict__ out_sse,
    int* __restrict__ out_splits,
    int* __restrict__ out_child_tidx,
    int* __restrict__ out_left_grand_tidx,
    int* __restrict__ out_right_grand_tidx,
    double* __restrict__ out_relaxed_obj) {

    const int job =
        static_cast<int>(blockIdx.x) * blockDim.x +
        static_cast<int>(threadIdx.x);

    if (job >= subtree_jobs) {
        return;
    }

    const int left_node = job * 2;
    const int right_node = left_node + 1;
    const int child_tidx = job % num_thresholds;

    double relaxed_obj = INFINITY;

    if (finite_double(node_relaxed_obj[left_node]) &&
        finite_double(node_relaxed_obj[right_node])) {
        relaxed_obj =
            node_relaxed_obj[left_node] +
            node_relaxed_obj[right_node] +
            lambda_eff;
    }

    out_relaxed_obj[job] = relaxed_obj;

    if (!finite_double(node_obj[left_node]) ||
        !finite_double(node_obj[right_node])) {

        out_obj[job] = INFINITY;
        out_sse[job] = INFINITY;
        out_splits[job] = 0;
        out_child_tidx[job] = -1;
        out_left_grand_tidx[job] = -1;
        out_right_grand_tidx[job] = -1;
        return;
    }

    out_obj[job] =
        node_obj[left_node] +
        node_obj[right_node] +
        lambda_eff;

    out_sse[job] =
        node_sse[left_node] +
        node_sse[right_node];

    out_splits[job] =
        1 +
        node_splits[left_node] +
        node_splits[right_node];

    out_child_tidx[job] = child_tidx;
    out_left_grand_tidx[job] = node_grand_tidx[left_node];
    out_right_grand_tidx[job] = node_grand_tidx[right_node];
}

[[maybe_unused]] __global__ void combine_depth3_subtree_candidates_tiled_kernel(
    int subtree_jobs,
    int child_start,
    int child_count,
    double lambda_eff,
    const double* __restrict__ node_obj,
    const double* __restrict__ node_sse,
    const int* __restrict__ node_splits,
    const int* __restrict__ node_grand_tidx,
    const double* __restrict__ node_relaxed_obj,
    double* __restrict__ out_obj,
    double* __restrict__ out_sse,
    int* __restrict__ out_splits,
    int* __restrict__ out_child_tidx,
    int* __restrict__ out_left_grand_tidx,
    int* __restrict__ out_right_grand_tidx,
    double* __restrict__ out_relaxed_obj) {

    const int job =
        static_cast<int>(blockIdx.x) * blockDim.x +
        static_cast<int>(threadIdx.x);

    if (job >= subtree_jobs) {
        return;
    }

    const int left_node = job * 2;
    const int right_node = left_node + 1;
    const int child_tidx = child_start + (job % child_count);

    double relaxed_obj = INFINITY;

    if (finite_double(node_relaxed_obj[left_node]) &&
        finite_double(node_relaxed_obj[right_node])) {
        relaxed_obj =
            node_relaxed_obj[left_node] +
            node_relaxed_obj[right_node] +
            lambda_eff;
    }

    out_relaxed_obj[job] = relaxed_obj;

    if (!finite_double(node_obj[left_node]) ||
        !finite_double(node_obj[right_node])) {

        out_obj[job] = INFINITY;
        out_sse[job] = INFINITY;
        out_splits[job] = 0;
        out_child_tidx[job] = -1;
        out_left_grand_tidx[job] = -1;
        out_right_grand_tidx[job] = -1;
        return;
    }

    out_obj[job] =
        node_obj[left_node] +
        node_obj[right_node] +
        lambda_eff;

    out_sse[job] =
        node_sse[left_node] +
        node_sse[right_node];

    out_splits[job] =
        1 +
        node_splits[left_node] +
        node_splits[right_node];

    out_child_tidx[job] = child_tidx;
    out_left_grand_tidx[job] = node_grand_tidx[left_node];
    out_right_grand_tidx[job] = node_grand_tidx[right_node];
}

__global__ void update_depth3_side_best_from_tile_kernel(
    int roots_in_batch,
    int child_count,
    const double* __restrict__ batch_obj,
    const double* __restrict__ batch_sse,
    const int* __restrict__ batch_splits,
    const int* __restrict__ batch_child_tidx,
    const int* __restrict__ batch_left_grand_tidx,
    const int* __restrict__ batch_right_grand_tidx,
    const double* __restrict__ batch_relaxed_obj,
    double* __restrict__ side_best_obj,
    double* __restrict__ side_best_sse,
    int* __restrict__ side_best_splits,
    int* __restrict__ side_best_child_tidx,
    int* __restrict__ side_best_left_grand_tidx,
    int* __restrict__ side_best_right_grand_tidx,
    double* __restrict__ side_relaxed_obj) {

    const int side_idx = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int side_jobs = roots_in_batch * 2;

    if (side_idx >= side_jobs || child_count <= 0) {
        return;
    }

    double best_obj = side_best_obj[side_idx];
    double best_sse = side_best_sse[side_idx];
    int best_splits = side_best_splits[side_idx];
    int best_child_tidx = side_best_child_tidx[side_idx];
    int best_left_grand_tidx = side_best_left_grand_tidx[side_idx];
    int best_right_grand_tidx = side_best_right_grand_tidx[side_idx];
    double best_relaxed_obj = side_relaxed_obj[side_idx];

    const std::size_t base =
        static_cast<std::size_t>(side_idx) *
        static_cast<std::size_t>(child_count);

    for (int local_child = tid;
         local_child < child_count;
         local_child += blockDim.x) {

        const std::size_t idx = base + static_cast<std::size_t>(local_child);

        const double relaxed = batch_relaxed_obj[idx];
        if (finite_double(relaxed) && relaxed < best_relaxed_obj) {
            best_relaxed_obj = relaxed;
        }

        const double obj = batch_obj[idx];
        if (finite_double(obj) && obj < best_obj) {
            best_obj = obj;
            best_sse = batch_sse[idx];
            best_splits = batch_splits[idx];
            best_child_tidx = batch_child_tidx[idx];
            best_left_grand_tidx = batch_left_grand_tidx[idx];
            best_right_grand_tidx = batch_right_grand_tidx[idx];
        }
    }

    __shared__ double s_obj[DEPTH3_BLOCK_SIZE];
    __shared__ double s_sse[DEPTH3_BLOCK_SIZE];
    __shared__ int s_splits[DEPTH3_BLOCK_SIZE];
    __shared__ int s_child_tidx[DEPTH3_BLOCK_SIZE];
    __shared__ int s_left_grand_tidx[DEPTH3_BLOCK_SIZE];
    __shared__ int s_right_grand_tidx[DEPTH3_BLOCK_SIZE];
    __shared__ double s_relaxed_obj[DEPTH3_BLOCK_SIZE];

    s_obj[tid] = best_obj;
    s_sse[tid] = best_sse;
    s_splits[tid] = best_splits;
    s_child_tidx[tid] = best_child_tidx;
    s_left_grand_tidx[tid] = best_left_grand_tidx;
    s_right_grand_tidx[tid] = best_right_grand_tidx;
    s_relaxed_obj[tid] = best_relaxed_obj;

    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const int other = tid + stride;

            if (s_obj[other] < s_obj[tid]) {
                s_obj[tid] = s_obj[other];
                s_sse[tid] = s_sse[other];
                s_splits[tid] = s_splits[other];
                s_child_tidx[tid] = s_child_tidx[other];
                s_left_grand_tidx[tid] = s_left_grand_tidx[other];
                s_right_grand_tidx[tid] = s_right_grand_tidx[other];
            }

            if (s_relaxed_obj[other] < s_relaxed_obj[tid]) {
                s_relaxed_obj[tid] = s_relaxed_obj[other];
            }
        }

        __syncthreads();
    }

    if (tid == 0) {
        side_best_obj[side_idx] = s_obj[0];
        side_best_sse[side_idx] = s_sse[0];
        side_best_splits[side_idx] = s_splits[0];
        side_best_child_tidx[side_idx] = s_child_tidx[0];
        side_best_left_grand_tidx[side_idx] = s_left_grand_tidx[0];
        side_best_right_grand_tidx[side_idx] = s_right_grand_tidx[0];
        side_relaxed_obj[side_idx] = s_relaxed_obj[0];
    }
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
    std::vector<int> ranks;

    std::vector<int> sorted_obs;

    std::vector<int> split_pos_to_tidx;
};

struct Depth1Best {
    double objective = std::numeric_limits<double>::infinity();
    double weighted_sse = std::numeric_limits<double>::infinity();
    int num_splits = 0;
    Split split;
};

struct Depth2SubtreeBest {
    double objective = std::numeric_limits<double>::infinity();
    double weighted_sse = std::numeric_limits<double>::infinity();
    int num_splits = 0;
    Split child_split;
    Split left_grand_split;
    Split right_grand_split;
};

struct Depth3Best {
    double objective = std::numeric_limits<double>::infinity();
    double weighted_sse = std::numeric_limits<double>::infinity();
    int num_splits = 0;

    Split root_split;
    Split left_split;
    Split right_split;

    Split ll_split;
    Split lr_split;
    Split rl_split;
    Split rr_split;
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

    int num_child_tiles = 0;
    int num_tile_host_downloads = 0;
};

struct Depth3Timing {
    double host_prepare_ms = 0.0;

    double cuda_alloc_ms = 0.0;
    double h2d_static_ms = 0.0;
    double ordered_arrays_ms = 0.0;
    double root_stats_kernel_ms = 0.0;
    double root_stats_d2h_ms = 0.0;

    double scout_roots_ms = 0.0;

    double search_total_ms = 0.0;
    double evaluate_roots_total_ms = 0.0;
    double evaluate_roots_filter_ms = 0.0;
    double selected_roots_h2d_ms = 0.0;
    double side_init_h2d_ms = 0.0;
    double prefix_kernel_ms = 0.0;
    double subtree_kernel_ms = 0.0;
    double side_reduce_kernel_ms = 0.0;
    double side_d2h_ms = 0.0;
    double host_batch_reduce_ms = 0.0;

    double warm_start_ms = 0.0;
    double cuda_free_ms = 0.0;
    double result_build_ms = 0.0;

    std::size_t evaluate_roots_calls = 0;
    std::size_t evaluate_root_batches = 0;
    std::size_t scout_roots_requested = 0;
    std::size_t scout_roots_unique = 0;
};

inline double depth3_ms_between(
    const std::chrono::steady_clock::time_point& a,
    const std::chrono::steady_clock::time_point& b) {

    return std::chrono::duration_cast<
        std::chrono::duration<double, std::milli>>(b - a)
        .count();
}

inline void print_depth3_timing(
    const Depth3Timing& timing,
    const SearchDiagnostics& search_diag) {

    std::cout
        << "depth3_timing_ms"
        << " host_prepare=" << timing.host_prepare_ms
        << " cuda_alloc=" << timing.cuda_alloc_ms
        << " h2d_static=" << timing.h2d_static_ms
        << " ordered_arrays=" << timing.ordered_arrays_ms
        << " root_stats_kernel=" << timing.root_stats_kernel_ms
        << " root_stats_d2h=" << timing.root_stats_d2h_ms
        << " scout_roots=" << timing.scout_roots_ms
        << " search_total=" << timing.search_total_ms
        << " evaluate_roots_total=" << timing.evaluate_roots_total_ms
        << " evaluate_roots_filter=" << timing.evaluate_roots_filter_ms
        << " selected_roots_h2d=" << timing.selected_roots_h2d_ms
        << " side_init_h2d=" << timing.side_init_h2d_ms
        << " prefix_kernel=" << timing.prefix_kernel_ms
        << " subtree_kernel=" << timing.subtree_kernel_ms
        << " side_reduce_kernel=" << timing.side_reduce_kernel_ms
        << " side_d2h=" << timing.side_d2h_ms
        << " host_batch_reduce=" << timing.host_batch_reduce_ms
        << " warm_start=" << timing.warm_start_ms
        << " cuda_free=" << timing.cuda_free_ms
        << " result_build=" << timing.result_build_ms
        << '\n';

    std::cout
        << "depth3_timing_counts"
        << " evaluate_roots_calls=" << timing.evaluate_roots_calls
        << " evaluate_root_batches=" << timing.evaluate_root_batches
        << " scout_roots_requested=" << timing.scout_roots_requested
        << " scout_roots_unique=" << timing.scout_roots_unique
        << " child_tiles=" << search_diag.num_child_tiles
        << " tile_host_downloads=" << search_diag.num_tile_host_downloads
        << " evaluated_roots=" << search_diag.num_evaluated_roots
        << " evaluated_subtrees=" << search_diag.num_evaluated_subtrees
        << " pruned_nodes=" << search_diag.num_pruned_nodes
        << '\n';
}

struct RootIntervalWorkDepth3 {
    int lo = 0;
    int hi = 0;
};

Dataset validate_nested_targets(const Dataset& input) {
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

RankThresholdGrid build_rank_threshold_grid_depth3(
    const Dataset& dataset,
    int min_samples_leaf) {

    RankThresholdGrid grid;

    grid.thresholds_by_feature.resize(
        static_cast<std::size_t>(dataset.p));

    grid.threshold_offsets.assign(
        static_cast<std::size_t>(dataset.p + 1),
        0);

    grid.ranks.assign(
        static_cast<std::size_t>(dataset.p * dataset.n),
        0);

    grid.sorted_obs.assign(
        static_cast<std::size_t>(dataset.p * dataset.n),
        0);

    grid.split_pos_to_tidx.assign(
        static_cast<std::size_t>(dataset.p * (dataset.n + 1)),
        -1);

    for (int f = 0; f < dataset.p; ++f) {
        grid.threshold_offsets[static_cast<std::size_t>(f)] =
            static_cast<int>(grid.threshold_feature.size());

        std::vector<std::pair<double, int>> vals;
        vals.reserve(static_cast<std::size_t>(dataset.n));

        for (int i = 0; i < dataset.n; ++i) {
            vals.emplace_back(
                dataset.x[static_cast<std::size_t>(i * dataset.p + f)],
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

            grid.ranks[static_cast<std::size_t>(
                f * dataset.n + obs)] = pos;

            grid.sorted_obs[static_cast<std::size_t>(
                f * dataset.n + pos)] = obs;
        }

        std::vector<double>& grid_f =
            grid.thresholds_by_feature[static_cast<std::size_t>(f)];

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

            const double threshold = 0.5 * (a + b);

            const int tidx =
                static_cast<int>(grid.threshold_feature.size());

            grid_f.push_back(threshold);

            grid.threshold_feature.push_back(f);
            grid.threshold_value.push_back(threshold);
            grid.threshold_split_pos.push_back(split_pos);

            grid.split_pos_to_tidx[static_cast<std::size_t>(
                f * (dataset.n + 1) + split_pos)] = tidx;
        }

        grid.threshold_offsets[static_cast<std::size_t>(f + 1)] =
            static_cast<int>(grid.threshold_feature.size());
    }

    return grid;
}

LeafAgg compute_stats_for_rows_depth3(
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

LeafAgg compute_stats_all_depth3(const Dataset& dataset) {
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

bool split_has_valid_feature_depth3(
    const Dataset& dataset,
    const Split& split) {

    return split.feature >= 0 &&
           split.feature < dataset.p &&
           std::isfinite(split.threshold);
}

bool row_goes_left_depth3(
    const Dataset& dataset,
    int row,
    const Split& split) {

    return dataset.x[static_cast<std::size_t>(
               row * dataset.p + split.feature)] <= split.threshold;
}

void split_rows_depth3(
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
        if (row_goes_left_depth3(dataset, row, split)) {
            left->push_back(row);
        } else {
            right->push_back(row);
        }
    }
}

bool feasible_rows_depth3(
    const Dataset& dataset,
    const std::vector<int>& left,
    const std::vector<int>& right,
    int min_samples_leaf,
    double min_weight_leaf) {

    if (static_cast<int>(left.size()) < min_samples_leaf ||
        static_cast<int>(right.size()) < min_samples_leaf) {
        return false;
    }

    const LeafAgg left_stats = compute_stats_for_rows_depth3(dataset, left);
    const LeafAgg right_stats = compute_stats_for_rows_depth3(dataset, right);

    return feasible_leaf_agg(left_stats, min_samples_leaf, min_weight_leaf) &&
           feasible_leaf_agg(right_stats, min_samples_leaf, min_weight_leaf);
}

std::optional<Split> snap_split_to_grid_depth3(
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

    if (!split_has_valid_feature_depth3(dataset, raw)) {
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

Depth1Best best_depth1_subtree_cpu_depth3(
    const Dataset& dataset,
    const std::vector<int>& rows,
    const std::vector<std::vector<double>>& thresholds,
    double lambda_eff,
    int min_samples_leaf,
    double min_weight_leaf) {

    Depth1Best best;

    const LeafAgg parent_stats =
        compute_stats_for_rows_depth3(dataset, rows);

    best.weighted_sse =
        leaf_loss_from_agg(parent_stats, dataset.q);

    best.objective = best.weighted_sse;
    best.num_splits = 0;
    best.split = Split{};

    std::vector<int> left;
    std::vector<int> right;

    for (int f = 0; f < dataset.p; ++f) {
        for (double t : thresholds[static_cast<std::size_t>(f)]) {
            const Split split{f, t};

            split_rows_depth3(dataset, rows, split, &left, &right);

            if (!feasible_rows_depth3(dataset, left, right, min_samples_leaf, min_weight_leaf)) {
                continue;
            }

            const LeafAgg left_stats =
                compute_stats_for_rows_depth3(dataset, left);

            const LeafAgg right_stats =
                compute_stats_for_rows_depth3(dataset, right);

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

Depth2SubtreeBest best_depth2_subtree_cpu_depth3(
    const Dataset& dataset,
    const std::vector<int>& rows,
    const std::vector<std::vector<double>>& thresholds,
    double lambda_eff,
    int min_samples_leaf,
    double min_weight_leaf) {

    Depth2SubtreeBest best;

    const LeafAgg parent_stats =
        compute_stats_for_rows_depth3(dataset, rows);

    best.weighted_sse =
        leaf_loss_from_agg(parent_stats, dataset.q);

    best.objective = best.weighted_sse;
    best.num_splits = 0;

    std::vector<int> child_left;
    std::vector<int> child_right;

    for (int f = 0; f < dataset.p; ++f) {
        for (double t : thresholds[static_cast<std::size_t>(f)]) {
            const Split child_split{f, t};

            split_rows_depth3(
                dataset,
                rows,
                child_split,
                &child_left,
                &child_right);

            if (!feasible_rows_depth3(
                    dataset,
                    child_left,
                    child_right,
                    min_samples_leaf,
                    min_weight_leaf)) {
                continue;
            }

            const Depth1Best left_best =
                best_depth1_subtree_cpu_depth3(
                    dataset,
                    child_left,
                    thresholds,
                    lambda_eff,
                    min_samples_leaf,
                    min_weight_leaf);

            const Depth1Best right_best =
                best_depth1_subtree_cpu_depth3(
                    dataset,
                    child_right,
                    thresholds,
                    lambda_eff,
                    min_samples_leaf,
                    min_weight_leaf);

            const double sse =
                left_best.weighted_sse +
                right_best.weighted_sse;

            const int splits =
                1 + left_best.num_splits + right_best.num_splits;

            const double obj =
                sse + lambda_eff * static_cast<double>(splits);

            if (obj < best.objective) {
                best.objective = obj;
                best.weighted_sse = sse;
                best.num_splits = splits;
                best.child_split = child_split;
                best.left_grand_split = left_best.split;
                best.right_grand_split = right_best.split;
            }
        }
    }

    return best;
}

Depth3Best best_depth3_tree_cpu(
    const Dataset& dataset,
    const std::vector<std::vector<double>>& thresholds,
    double lambda_eff,
    int min_samples_leaf,
    double min_weight_leaf) {

    std::vector<int> all_rows(static_cast<std::size_t>(dataset.n));

    for (int i = 0; i < dataset.n; ++i) {
        all_rows[static_cast<std::size_t>(i)] = i;
    }

    Depth3Best best;

    const LeafAgg total_stats =
        compute_stats_for_rows_depth3(dataset, all_rows);

    best.weighted_sse =
        leaf_loss_from_agg(total_stats, dataset.q);

    best.objective = best.weighted_sse;
    best.num_splits = 0;

    std::vector<int> root_left;
    std::vector<int> root_right;

    for (int f = 0; f < dataset.p; ++f) {
        for (double t : thresholds[static_cast<std::size_t>(f)]) {
            const Split root_split{f, t};

            split_rows_depth3(
                dataset,
                all_rows,
                root_split,
                &root_left,
                &root_right);

            if (!feasible_rows_depth3(dataset, root_left, root_right, min_samples_leaf, min_weight_leaf)) {
                continue;
            }

            const Depth2SubtreeBest left_best =
                best_depth2_subtree_cpu_depth3(
                    dataset,
                    root_left,
                    thresholds,
                    lambda_eff,
                    min_samples_leaf,
                    min_weight_leaf);

            const Depth2SubtreeBest right_best =
                best_depth2_subtree_cpu_depth3(
                    dataset,
                    root_right,
                    thresholds,
                    lambda_eff,
                    min_samples_leaf,
                    min_weight_leaf);

            const double sse =
                left_best.weighted_sse +
                right_best.weighted_sse;

            const int splits =
                1 + left_best.num_splits + right_best.num_splits;

            const double obj =
                sse + lambda_eff * static_cast<double>(splits);

            if (obj < best.objective) {
                best.objective = obj;
                best.weighted_sse = sse;
                best.num_splits = splits;

                best.root_split = root_split;
                best.left_split = left_best.child_split;
                best.right_split = right_best.child_split;

                best.ll_split = left_best.left_grand_split;
                best.lr_split = left_best.right_grand_split;
                best.rl_split = right_best.left_grand_split;
                best.rr_split = right_best.right_grand_split;
            }
        }
    }

    return best;
}

std::optional<Depth1Best> evaluate_fixed_depth1_depth3(
    const Dataset& dataset,
    const std::vector<int>& rows,
    const Split& split,
    double lambda_eff,
    int min_samples_leaf,
    double min_weight_leaf) {

    Depth1Best out;

    const LeafAgg parent_stats =
        compute_stats_for_rows_depth3(dataset, rows);

    out.weighted_sse =
        leaf_loss_from_agg(parent_stats, dataset.q);

    out.objective = out.weighted_sse;
    out.num_splits = 0;

    if (!split.valid()) {
        return out;
    }

    if (!split_has_valid_feature_depth3(dataset, split)) {
        return std::nullopt;
    }

    std::vector<int> left;
    std::vector<int> right;

    split_rows_depth3(dataset, rows, split, &left, &right);

    if (!feasible_rows_depth3(dataset, left, right, min_samples_leaf, min_weight_leaf)) {
        return std::nullopt;
    }

    const LeafAgg left_stats =
        compute_stats_for_rows_depth3(dataset, left);

    const LeafAgg right_stats =
        compute_stats_for_rows_depth3(dataset, right);

    out.weighted_sse =
        leaf_loss_from_agg(left_stats, dataset.q) +
        leaf_loss_from_agg(right_stats, dataset.q);

    out.objective = out.weighted_sse + lambda_eff;
    out.num_splits = 1;
    out.split = split;

    return out;
}

std::optional<Depth2SubtreeBest> evaluate_fixed_depth2_subtree_depth3(
    const Dataset& dataset,
    const std::vector<int>& rows,
    const Split& child_split,
    const Split& left_grand_split,
    const Split& right_grand_split,
    double lambda_eff,
    int min_samples_leaf,
    double min_weight_leaf) {

    Depth2SubtreeBest out;

    const LeafAgg parent_stats =
        compute_stats_for_rows_depth3(dataset, rows);

    out.weighted_sse =
        leaf_loss_from_agg(parent_stats, dataset.q);

    out.objective = out.weighted_sse;
    out.num_splits = 0;

    if (!child_split.valid()) {
        return out;
    }

    if (!split_has_valid_feature_depth3(dataset, child_split)) {
        return std::nullopt;
    }

    std::vector<int> child_left;
    std::vector<int> child_right;

    split_rows_depth3(
        dataset,
        rows,
        child_split,
        &child_left,
        &child_right);

    if (!feasible_rows_depth3(
            dataset,
            child_left,
            child_right,
            min_samples_leaf,
            min_weight_leaf)) {
        return std::nullopt;
    }

    const auto left_best =
        evaluate_fixed_depth1_depth3(
            dataset,
            child_left,
            left_grand_split,
            lambda_eff,
            min_samples_leaf,
            min_weight_leaf);

    if (!left_best.has_value()) {
        return std::nullopt;
    }

    const auto right_best =
        evaluate_fixed_depth1_depth3(
            dataset,
            child_right,
            right_grand_split,
            lambda_eff,
            min_samples_leaf,
            min_weight_leaf);

    if (!right_best.has_value()) {
        return std::nullopt;
    }

    out.weighted_sse =
        left_best->weighted_sse +
        right_best->weighted_sse;

    out.num_splits =
        1 + left_best->num_splits + right_best->num_splits;

    out.objective =
        out.weighted_sse +
        lambda_eff * static_cast<double>(out.num_splits);

    out.child_split = child_split;
    out.left_grand_split = left_best->split;
    out.right_grand_split = right_best->split;

    return out;
}

std::optional<Depth3Best> evaluate_warm_start_depth3(
    const Dataset& dataset,
    const std::vector<std::vector<double>>& thresholds,
    const WarmStartTree& warm_start,
    double lambda_eff,
    int min_samples_leaf,
    double min_weight_leaf) {

    const auto root =
        snap_split_to_grid_depth3(
            dataset,
            thresholds,
            Split{warm_start.root_feature, warm_start.root_threshold},
            true);

    if (!root.has_value()) {
        return std::nullopt;
    }

    const auto left =
        snap_split_to_grid_depth3(
            dataset,
            thresholds,
            Split{warm_start.left_feature, warm_start.left_threshold},
            false);

    if (!left.has_value()) {
        return std::nullopt;
    }

    const auto right =
        snap_split_to_grid_depth3(
            dataset,
            thresholds,
            Split{warm_start.right_feature, warm_start.right_threshold},
            false);

    if (!right.has_value()) {
        return std::nullopt;
    }

    const auto ll =
        snap_split_to_grid_depth3(
            dataset,
            thresholds,
            Split{warm_start.ll_feature, warm_start.ll_threshold},
            false);

    if (!ll.has_value()) {
        return std::nullopt;
    }

    const auto lr =
        snap_split_to_grid_depth3(
            dataset,
            thresholds,
            Split{warm_start.lr_feature, warm_start.lr_threshold},
            false);

    if (!lr.has_value()) {
        return std::nullopt;
    }

    const auto rl =
        snap_split_to_grid_depth3(
            dataset,
            thresholds,
            Split{warm_start.rl_feature, warm_start.rl_threshold},
            false);

    if (!rl.has_value()) {
        return std::nullopt;
    }

    const auto rr =
        snap_split_to_grid_depth3(
            dataset,
            thresholds,
            Split{warm_start.rr_feature, warm_start.rr_threshold},
            false);

    if (!rr.has_value()) {
        return std::nullopt;
    }

    std::vector<int> all_rows(static_cast<std::size_t>(dataset.n));

    for (int i = 0; i < dataset.n; ++i) {
        all_rows[static_cast<std::size_t>(i)] = i;
    }

    std::vector<int> root_left;
    std::vector<int> root_right;

    split_rows_depth3(
        dataset,
        all_rows,
        *root,
        &root_left,
        &root_right);

    if (!feasible_rows_depth3(dataset, root_left, root_right, min_samples_leaf, min_weight_leaf)) {
        return std::nullopt;
    }

    const auto left_subtree =
        evaluate_fixed_depth2_subtree_depth3(
            dataset,
            root_left,
            *left,
            *ll,
            *lr,
            lambda_eff,
            min_samples_leaf,
            min_weight_leaf);

    if (!left_subtree.has_value()) {
        return std::nullopt;
    }

    const auto right_subtree =
        evaluate_fixed_depth2_subtree_depth3(
            dataset,
            root_right,
            *right,
            *rl,
            *rr,
            lambda_eff,
            min_samples_leaf,
            min_weight_leaf);

    if (!right_subtree.has_value()) {
        return std::nullopt;
    }

    Depth3Best out;

    out.weighted_sse =
        left_subtree->weighted_sse +
        right_subtree->weighted_sse;

    out.num_splits =
        1 +
        left_subtree->num_splits +
        right_subtree->num_splits;

    out.objective =
        out.weighted_sse +
        lambda_eff * static_cast<double>(out.num_splits);

    out.root_split = *root;
    out.left_split = left_subtree->child_split;
    out.right_split = right_subtree->child_split;

    out.ll_split = left_subtree->left_grand_split;
    out.lr_split = left_subtree->right_grand_split;
    out.rl_split = right_subtree->left_grand_split;
    out.rr_split = right_subtree->right_grand_split;

    return out;
}

WarmStartDiagnostics maybe_improve_with_warm_start_depth3(
    const Dataset& dataset,
    const std::vector<std::vector<double>>& thresholds,
    const std::optional<WarmStartTree>& warm_start,
    double lambda_eff,
    int min_samples_leaf,
    double min_weight_leaf,
    Depth3Best* best) {

    WarmStartDiagnostics diag;
    diag.provided = warm_start.has_value();

    if (!warm_start.has_value()) {
        return diag;
    }

    const auto ws =
        evaluate_warm_start_depth3(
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

TreeConfig config_from_depth3_best(
    const Depth3Best& best) {

    TreeConfig cfg{};

    cfg.root_feature = best.root_split.feature;
    cfg.root_threshold = best.root_split.threshold;

    cfg.left_feature = best.left_split.feature;
    cfg.left_threshold = best.left_split.threshold;

    cfg.right_feature = best.right_split.feature;
    cfg.right_threshold = best.right_split.threshold;

    cfg.ll_feature = best.ll_split.feature;
    cfg.ll_threshold = best.ll_split.threshold;

    cfg.lr_feature = best.lr_split.feature;
    cfg.lr_threshold = best.lr_split.threshold;

    cfg.rl_feature = best.rl_split.feature;
    cfg.rl_threshold = best.rl_split.threshold;

    cfg.rr_feature = best.rr_split.feature;
    cfg.rr_threshold = best.rr_split.threshold;

    return cfg;
}

void append_leaf_summary_depth3(
    const Dataset& dataset,
    const std::vector<int>& rows,
    SolveResult* result) {

    const LeafAgg stats =
        compute_stats_for_rows_depth3(dataset, rows);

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

void append_subtree_leaves_depth3(
    const Dataset& dataset,
    const std::vector<int>& rows,
    const Split& child_split,
    const Split& left_grand_split,
    const Split& right_grand_split,
    SolveResult* result) {

    if (!child_split.valid()) {
        append_leaf_summary_depth3(dataset, rows, result);
        return;
    }

    std::vector<int> child_left;
    std::vector<int> child_right;

    split_rows_depth3(
        dataset,
        rows,
        child_split,
        &child_left,
        &child_right);

    if (left_grand_split.valid()) {
        std::vector<int> ll;
        std::vector<int> lr;

        split_rows_depth3(
            dataset,
            child_left,
            left_grand_split,
            &ll,
            &lr);

        append_leaf_summary_depth3(dataset, ll, result);
        append_leaf_summary_depth3(dataset, lr, result);
    } else {
        append_leaf_summary_depth3(dataset, child_left, result);
    }

    if (right_grand_split.valid()) {
        std::vector<int> rl;
        std::vector<int> rr;

        split_rows_depth3(
            dataset,
            child_right,
            right_grand_split,
            &rl,
            &rr);

        append_leaf_summary_depth3(dataset, rl, result);
        append_leaf_summary_depth3(dataset, rr, result);
    } else {
        append_leaf_summary_depth3(dataset, child_right, result);
    }
}

void fill_leaf_summaries_depth3(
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
        append_leaf_summary_depth3(dataset, all_rows, result);
        result->num_leaves = 1;
        return;
    }

    std::vector<int> root_left;
    std::vector<int> root_right;

    split_rows_depth3(
        dataset,
        all_rows,
        Split{config.root_feature, config.root_threshold},
        &root_left,
        &root_right);

    append_subtree_leaves_depth3(
        dataset,
        root_left,
        Split{config.left_feature, config.left_threshold},
        Split{config.ll_feature, config.ll_threshold},
        Split{config.lr_feature, config.lr_threshold},
        result);

    append_subtree_leaves_depth3(
        dataset,
        root_right,
        Split{config.right_feature, config.right_threshold},
        Split{config.rl_feature, config.rl_threshold},
        Split{config.rr_feature, config.rr_threshold},
        result);

    result->num_leaves =
        static_cast<int>(result->leaf_counts.size());
}

void fill_legacy_predictions_depth3(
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

    if (!result->leaf_centroids.empty()) {
        result->config.pred_LL = result->leaf_centroids[0];
    }

    if (result->leaf_centroids.size() > 1) {
        result->config.pred_LR = result->leaf_centroids[1];
    }

    if (result->leaf_centroids.size() > 2) {
        result->config.pred_RL = result->leaf_centroids[2];
    }

    if (result->leaf_centroids.size() > 3) {
        result->config.pred_RR = result->leaf_centroids[3];
    }
}

ObjectiveMode normalized_objective_mode_depth3(
    const SolverOptions& options) {

    if (options.ncut_corrected) {
        return ObjectiveMode::NCutVariableLeaf;
    }

    return options.objective_mode;
}

SolveResult solve_nested_from_best(
    const Dataset& dataset,
    const SolverOptions& options,
    const Depth3Best& best,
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

    result.config = config_from_depth3_best(best);

    fill_leaf_summaries_depth3(dataset, result.config, &result);
    fill_legacy_predictions_depth3(dataset, &result);

    result.error = result.objective;
    result.depth = 3;
    result.q = dataset.q;
    result.lambda_eff = effective_lambda_from_options(options);

    result.original_n = dataset.original_n > 0 ? dataset.original_n : dataset.n;
    result.n_positive_weight =
        dataset.n_positive_weight > 0 ? dataset.n_positive_weight : dataset.n;
    result.n_zero_weight_dropped = dataset.n_zero_weight_dropped;
    result.weight_sum = dataset.weight_sum;
    result.weight_max = dataset.weight_max;
    result.survival_mode = options.survival_mode;
    result.tau = options.tau;

    result.global_optimality_certified =
        options.mode == SolveMode::Exact;

    result.mode = solve_mode_to_string(options.mode);
    result.objective_mode =
        (options.survival_mode && dataset.q == 1)
            ? "survival_ipcw_brier"
            : objective_mode_to_string(normalized_objective_mode_depth3(options));
    result.core_objective =
        dataset.q == 1 ? "weighted_scalar_sse" : "weighted_multioutput_sse";
    result.backend = backend_mode_to_string(backend);

    result.runtime_ms = runtime_ms;

    result.warm_start_provided = warm_diag.provided;
    result.warm_start_feasible = warm_diag.feasible;
    result.warm_start_used_as_candidate = warm_diag.used_as_candidate;
    result.warm_start_improved_solution = warm_diag.improved_solution;
    result.warm_start_objective = warm_diag.objective;

    result.num_pruned_nodes = search_diag.num_pruned_nodes;
    result.num_evaluated_roots = search_diag.num_evaluated_roots;
    result.num_evaluated_subtrees = search_diag.num_evaluated_subtrees;

    return result;
}

void reject_unsupported_options_for_depth3(
    const SolverOptions& options) {

    if (options.use_eig_pruning_lb) {
        throw std::invalid_argument(
            "--eig-pruning-lb requested, but nested_search.cu does not yet "
            "implement a certified eigenvalue lower-bound pruning path.");
    }

    if (options.min_samples_leaf < 1) {
        throw std::invalid_argument("min_samples_leaf must be >= 1.");
    }

    if (!std::isfinite(options.min_weight_leaf) ||
        options.min_weight_leaf < 0.0) {
        throw std::invalid_argument(
            "min_weight_leaf must be finite and >= 0.");
    }
}

int choose_root_batch_size_depth3(
    int num_thresholds,
    int requested) {

    if (num_thresholds <= 0) {
        return 0;
    }

    if (requested > 0) {
        return std::max(1, std::min(requested, num_thresholds));
    }

    return std::min(16, num_thresholds);
}

[[maybe_unused]] Depth3Best best_from_cuda_depth3_outputs(
    const std::vector<int>& threshold_feature,
    const std::vector<double>& threshold_value,
    const std::vector<int>& h_root_valid,
    const std::vector<double>& h_root_left_loss,
    const std::vector<double>& h_root_right_loss,
    double no_split_objective,
    double no_split_sse,
    double lambda_eff,
    const std::vector<double>& batch_obj,
    const std::vector<double>& batch_sse,
    const std::vector<int>& batch_splits,
    const std::vector<int>& batch_child_tidx,
    const std::vector<int>& batch_left_grand_tidx,
    const std::vector<int>& batch_right_grand_tidx,
    int root_start,
    int roots_in_batch,
    Depth3Best current_best) {

    const int num_thresholds =
        static_cast<int>(threshold_feature.size());

    Depth3Best best = current_best;

    if (!std::isfinite(best.objective)) {
        best.objective = no_split_objective;
        best.weighted_sse = no_split_sse;
        best.num_splits = 0;
    }

    for (int local_root = 0; local_root < roots_in_batch; ++local_root) {
        const int root_tidx = root_start + local_root;

        if (h_root_valid[static_cast<std::size_t>(root_tidx)] == 0) {
            continue;
        }

        double best_left_obj =
            h_root_left_loss[static_cast<std::size_t>(root_tidx)];
        double best_left_sse = best_left_obj;
        int best_left_splits = 0;
        int best_left_child_tidx = -1;
        int best_ll_tidx = -1;
        int best_lr_tidx = -1;

        double best_right_obj =
            h_root_right_loss[static_cast<std::size_t>(root_tidx)];
        double best_right_sse = best_right_obj;
        int best_right_splits = 0;
        int best_right_child_tidx = -1;
        int best_rl_tidx = -1;
        int best_rr_tidx = -1;

        for (int side = 0; side < 2; ++side) {
            for (int child_tidx = 0;
                 child_tidx < num_thresholds;
                 ++child_tidx) {

                const std::size_t idx =
                    (static_cast<std::size_t>(local_root) * 2ULL +
                     static_cast<std::size_t>(side)) *
                        static_cast<std::size_t>(num_thresholds) +
                    static_cast<std::size_t>(child_tidx);

                if (!std::isfinite(batch_obj[idx])) {
                    continue;
                }

                if (side == 0 && batch_obj[idx] < best_left_obj) {
                    best_left_obj = batch_obj[idx];
                    best_left_sse = batch_sse[idx];
                    best_left_splits = batch_splits[idx];
                    best_left_child_tidx = batch_child_tidx[idx];
                    best_ll_tidx = batch_left_grand_tidx[idx];
                    best_lr_tidx = batch_right_grand_tidx[idx];
                }

                if (side == 1 && batch_obj[idx] < best_right_obj) {
                    best_right_obj = batch_obj[idx];
                    best_right_sse = batch_sse[idx];
                    best_right_splits = batch_splits[idx];
                    best_right_child_tidx = batch_child_tidx[idx];
                    best_rl_tidx = batch_left_grand_tidx[idx];
                    best_rr_tidx = batch_right_grand_tidx[idx];
                }
            }
        }

        const double weighted_sse =
            best_left_sse +
            best_right_sse;

        const int num_splits =
            1 + best_left_splits + best_right_splits;

        const double objective =
            weighted_sse +
            lambda_eff * static_cast<double>(num_splits);

        if (objective < best.objective) {
            best.objective = objective;
            best.weighted_sse = weighted_sse;
            best.num_splits = num_splits;

            best.root_split.feature =
                threshold_feature[static_cast<std::size_t>(root_tidx)];
            best.root_split.threshold =
                threshold_value[static_cast<std::size_t>(root_tidx)];

            if (best_left_child_tidx >= 0) {
                best.left_split.feature =
                    threshold_feature[static_cast<std::size_t>(best_left_child_tidx)];
                best.left_split.threshold =
                    threshold_value[static_cast<std::size_t>(best_left_child_tidx)];
            } else {
                best.left_split = Split{};
            }

            if (best_right_child_tidx >= 0) {
                best.right_split.feature =
                    threshold_feature[static_cast<std::size_t>(best_right_child_tidx)];
                best.right_split.threshold =
                    threshold_value[static_cast<std::size_t>(best_right_child_tidx)];
            } else {
                best.right_split = Split{};
            }

            if (best_ll_tidx >= 0) {
                best.ll_split.feature =
                    threshold_feature[static_cast<std::size_t>(best_ll_tidx)];
                best.ll_split.threshold =
                    threshold_value[static_cast<std::size_t>(best_ll_tidx)];
            } else {
                best.ll_split = Split{};
            }

            if (best_lr_tidx >= 0) {
                best.lr_split.feature =
                    threshold_feature[static_cast<std::size_t>(best_lr_tidx)];
                best.lr_split.threshold =
                    threshold_value[static_cast<std::size_t>(best_lr_tidx)];
            } else {
                best.lr_split = Split{};
            }

            if (best_rl_tidx >= 0) {
                best.rl_split.feature =
                    threshold_feature[static_cast<std::size_t>(best_rl_tidx)];
                best.rl_split.threshold =
                    threshold_value[static_cast<std::size_t>(best_rl_tidx)];
            } else {
                best.rl_split = Split{};
            }

            if (best_rr_tidx >= 0) {
                best.rr_split.feature =
                    threshold_feature[static_cast<std::size_t>(best_rr_tidx)];
                best.rr_split.threshold =
                    threshold_value[static_cast<std::size_t>(best_rr_tidx)];
            } else {
                best.rr_split = Split{};
            }
        }
    }

    return best;
}

[[maybe_unused]] Depth3Best best_from_selected_cuda_depth3_outputs(
    const std::vector<int>& threshold_feature,
    const std::vector<double>& threshold_value,
    const std::vector<int>& h_root_valid,
    const std::vector<double>& h_root_left_loss,
    const std::vector<double>& h_root_right_loss,
    double no_split_objective,
    double no_split_sse,
    double lambda_eff,
    const std::vector<int>& root_tidx_by_local,
    const std::vector<double>& batch_obj,
    const std::vector<double>& batch_sse,
    const std::vector<int>& batch_splits,
    const std::vector<int>& batch_child_tidx,
    const std::vector<int>& batch_left_grand_tidx,
    const std::vector<int>& batch_right_grand_tidx,
    const std::vector<double>& batch_relaxed_obj,
    Depth3Best current_best,
    std::vector<double>* left_relaxed_bound,
    std::vector<double>* right_relaxed_bound) {

    const int num_thresholds =
        static_cast<int>(threshold_feature.size());

    const int roots_in_batch =
        static_cast<int>(root_tidx_by_local.size());

    Depth3Best best = current_best;

    if (!std::isfinite(best.objective)) {
        best.objective = no_split_objective;
        best.weighted_sse = no_split_sse;
        best.num_splits = 0;
    }

    for (int local_root = 0; local_root < roots_in_batch; ++local_root) {
        const int root_tidx =
            root_tidx_by_local[static_cast<std::size_t>(local_root)];

        if (root_tidx < 0 || root_tidx >= num_thresholds) {
            continue;
        }

        double relaxed_left_obj =
            h_root_left_loss[static_cast<std::size_t>(root_tidx)];

        double relaxed_right_obj =
            h_root_right_loss[static_cast<std::size_t>(root_tidx)];

        if (h_root_valid[static_cast<std::size_t>(root_tidx)] == 0) {
            if (left_relaxed_bound != nullptr) {
                (*left_relaxed_bound)[static_cast<std::size_t>(root_tidx)] =
                    INFINITY;
            }
            if (right_relaxed_bound != nullptr) {
                (*right_relaxed_bound)[static_cast<std::size_t>(root_tidx)] =
                    INFINITY;
            }
            continue;
        }

        double best_left_obj =
            h_root_left_loss[static_cast<std::size_t>(root_tidx)];
        double best_left_sse = best_left_obj;
        int best_left_splits = 0;
        int best_left_child_tidx = -1;
        int best_ll_tidx = -1;
        int best_lr_tidx = -1;

        double best_right_obj =
            h_root_right_loss[static_cast<std::size_t>(root_tidx)];
        double best_right_sse = best_right_obj;
        int best_right_splits = 0;
        int best_right_child_tidx = -1;
        int best_rl_tidx = -1;
        int best_rr_tidx = -1;

        for (int side = 0; side < 2; ++side) {
            for (int child_tidx = 0;
                 child_tidx < num_thresholds;
                 ++child_tidx) {

                const std::size_t idx =
                    (static_cast<std::size_t>(local_root) * 2ULL +
                     static_cast<std::size_t>(side)) *
                        static_cast<std::size_t>(num_thresholds) +
                    static_cast<std::size_t>(child_tidx);

                if (std::isfinite(batch_relaxed_obj[idx])) {
                    if (side == 0 && batch_relaxed_obj[idx] < relaxed_left_obj) {
                        relaxed_left_obj = batch_relaxed_obj[idx];
                    }

                    if (side == 1 && batch_relaxed_obj[idx] < relaxed_right_obj) {
                        relaxed_right_obj = batch_relaxed_obj[idx];
                    }
                }

                if (!std::isfinite(batch_obj[idx])) {
                    continue;
                }

                if (side == 0 && batch_obj[idx] < best_left_obj) {
                    best_left_obj = batch_obj[idx];
                    best_left_sse = batch_sse[idx];
                    best_left_splits = batch_splits[idx];
                    best_left_child_tidx = batch_child_tidx[idx];
                    best_ll_tidx = batch_left_grand_tidx[idx];
                    best_lr_tidx = batch_right_grand_tidx[idx];
                }

                if (side == 1 && batch_obj[idx] < best_right_obj) {
                    best_right_obj = batch_obj[idx];
                    best_right_sse = batch_sse[idx];
                    best_right_splits = batch_splits[idx];
                    best_right_child_tidx = batch_child_tidx[idx];
                    best_rl_tidx = batch_left_grand_tidx[idx];
                    best_rr_tidx = batch_right_grand_tidx[idx];
                }
            }
        }

        if (left_relaxed_bound != nullptr) {
            (*left_relaxed_bound)[static_cast<std::size_t>(root_tidx)] =
                relaxed_left_obj;
        }

        if (right_relaxed_bound != nullptr) {
            (*right_relaxed_bound)[static_cast<std::size_t>(root_tidx)] =
                relaxed_right_obj;
        }

        const double weighted_sse =
            best_left_sse +
            best_right_sse;

        const int num_splits =
            1 + best_left_splits + best_right_splits;

        const double objective =
            weighted_sse +
            lambda_eff * static_cast<double>(num_splits);

        if (objective < best.objective) {
            best.objective = objective;
            best.weighted_sse = weighted_sse;
            best.num_splits = num_splits;

            best.root_split.feature =
                threshold_feature[static_cast<std::size_t>(root_tidx)];
            best.root_split.threshold =
                threshold_value[static_cast<std::size_t>(root_tidx)];

            if (best_left_child_tidx >= 0) {
                best.left_split.feature =
                    threshold_feature[static_cast<std::size_t>(best_left_child_tidx)];
                best.left_split.threshold =
                    threshold_value[static_cast<std::size_t>(best_left_child_tidx)];
            } else {
                best.left_split = Split{};
            }

            if (best_right_child_tidx >= 0) {
                best.right_split.feature =
                    threshold_feature[static_cast<std::size_t>(best_right_child_tidx)];
                best.right_split.threshold =
                    threshold_value[static_cast<std::size_t>(best_right_child_tidx)];
            } else {
                best.right_split = Split{};
            }

            if (best_ll_tidx >= 0) {
                best.ll_split.feature =
                    threshold_feature[static_cast<std::size_t>(best_ll_tidx)];
                best.ll_split.threshold =
                    threshold_value[static_cast<std::size_t>(best_ll_tidx)];
            } else {
                best.ll_split = Split{};
            }

            if (best_lr_tidx >= 0) {
                best.lr_split.feature =
                    threshold_feature[static_cast<std::size_t>(best_lr_tidx)];
                best.lr_split.threshold =
                    threshold_value[static_cast<std::size_t>(best_lr_tidx)];
            } else {
                best.lr_split = Split{};
            }

            if (best_rl_tidx >= 0) {
                best.rl_split.feature =
                    threshold_feature[static_cast<std::size_t>(best_rl_tidx)];
                best.rl_split.threshold =
                    threshold_value[static_cast<std::size_t>(best_rl_tidx)];
            } else {
                best.rl_split = Split{};
            }

            if (best_rr_tidx >= 0) {
                best.rr_split.feature =
                    threshold_feature[static_cast<std::size_t>(best_rr_tidx)];
                best.rr_split.threshold =
                    threshold_value[static_cast<std::size_t>(best_rr_tidx)];
            } else {
                best.rr_split = Split{};
            }
        }
    }

    return best;
}

}

SolveResult solve_nested_weighted_tree_cpu_reference(
    const Dataset& dataset_input,
    const std::optional<WarmStartTree>& warm_start,
    const SolverOptions& options_input) {

    SolverOptions options = options_input;
    options.backend = BackendMode::CPUReference;

    reject_unsupported_options_for_depth3(options);

    const auto t0 = std::chrono::steady_clock::now();

    Dataset dataset = validate_nested_targets(dataset_input);

    const LeafAgg total_stats =
        compute_stats_all_depth3(dataset);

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
        build_rank_threshold_grid_depth3(
            dataset,
            options.min_samples_leaf);

    SearchDiagnostics search_diag;
    search_diag.num_evaluated_roots =
        static_cast<int>(threshold_grid.threshold_feature.size());

    search_diag.num_evaluated_subtrees =
        search_diag.num_evaluated_roots *
        2 *
        static_cast<int>(threshold_grid.threshold_feature.size());

    Depth3Best best =
        best_depth3_tree_cpu(
            dataset,
            threshold_grid.thresholds_by_feature,
            lambda_eff,
            options.min_samples_leaf,
            options.min_weight_leaf);

    WarmStartDiagnostics warm_diag =
        maybe_improve_with_warm_start_depth3(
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

    return solve_nested_from_best(
        dataset,
        options,
        best,
        BackendMode::CPUReference,
        runtime_ms,
        warm_diag,
        search_diag);
}

SolveResult solve_nested_weighted_tree_gpu(
    const Dataset& dataset_input,
    const std::optional<WarmStartTree>& warm_start,
    const SolverOptions& options_input) {

    SolverOptions options = options_input;
    options.backend = BackendMode::CUDA;

    reject_unsupported_options_for_depth3(options);

    const auto t0 = std::chrono::steady_clock::now();
    Depth3Timing timing;

    Dataset dataset = validate_nested_targets(dataset_input);

    const double lambda_eff = effective_lambda_from_options(options);

    const LeafAgg total_stats = compute_stats_all_depth3(dataset);

    if (!feasible_leaf_agg(
            total_stats,
            options.min_samples_leaf,
            options.min_weight_leaf)) {
        throw std::invalid_argument(
            "No feasible root leaf: total positive-weight mass/count is below "
            "min_samples_leaf or min_weight_leaf.");
    }

    const double no_split_sse = leaf_loss_from_agg(total_stats, dataset.q);
    const double no_split_objective = no_split_sse;

    const RankThresholdGrid threshold_grid =
        build_rank_threshold_grid_depth3(
            dataset,
            options.min_samples_leaf);

    const int num_thresholds =
        static_cast<int>(threshold_grid.threshold_feature.size());

    SearchDiagnostics search_diag;
    search_diag.num_pruned_nodes = 0;
    search_diag.num_evaluated_roots = 0;
    search_diag.num_evaluated_subtrees = 0;

    Depth3Best best;
    best.objective = no_split_objective;
    best.weighted_sse = no_split_sse;
    best.num_splits = 0;

    timing.host_prepare_ms =
        depth3_ms_between(t0, std::chrono::steady_clock::now());

    if (num_thresholds == 0) {

        WarmStartDiagnostics warm_diag =
            maybe_improve_with_warm_start_depth3(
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

        return solve_nested_from_best(
            dataset,
            options,
            best,
            BackendMode::CUDA,
            runtime_ms,
            warm_diag,
            search_diag);
    }

    const std::size_t n_size = static_cast<std::size_t>(dataset.n);
    const std::size_t nq_size =
        static_cast<std::size_t>(dataset.n) *
        static_cast<std::size_t>(dataset.q);
    const std::size_t np_size =
        static_cast<std::size_t>(dataset.n) *
        static_cast<std::size_t>(dataset.p);
    const std::size_t npq_size =
        np_size * static_cast<std::size_t>(dataset.q);
    const std::size_t ppn_size =
        static_cast<std::size_t>(dataset.p) *
        static_cast<std::size_t>(dataset.p) *
        static_cast<std::size_t>(dataset.n);
    const std::size_t threshold_size = static_cast<std::size_t>(num_thresholds);

    const int root_batch_size =
        choose_root_batch_size_depth3(
            num_thresholds,
            options.max_root_batch_size);

    const std::size_t root_batch_size_size =
        static_cast<std::size_t>(root_batch_size);

    const int child_tile_size =
        std::max(dataset.p, std::max(1, std::min(num_thresholds, DEPTH3_CHILD_TILE_SIZE)));

    const std::size_t child_tile_size_size =
        static_cast<std::size_t>(child_tile_size);

    const std::size_t subtree_jobs_size =
        root_batch_size_size *
        static_cast<std::size_t>(2) *
        child_tile_size_size;

    const std::size_t node_jobs_size =
        subtree_jobs_size * static_cast<std::size_t>(2);

    const std::size_t feature_node_jobs_size =
        node_jobs_size * static_cast<std::size_t>(dataset.p);

    if (feature_node_jobs_size >
            static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        node_jobs_size >
            static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        subtree_jobs_size >
            static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error(
            "Depth-3 CUDA tile exceeds int indexing range. "
            "Reduce DEPTH3_CHILD_TILE_SIZE or --max-root-batch-size.");
    }

    const std::size_t w_bytes = sizeof(double) * n_size;
    const std::size_t wr_bytes = sizeof(double) * nq_size;
    const std::size_t ranks_bytes = sizeof(int) * np_size;
    const std::size_t sorted_obs_bytes = sizeof(int) * np_size;
    const std::size_t ord_ranks_bytes = sizeof(int) * ppn_size;
    const std::size_t ord_scalar_bytes = sizeof(double) * np_size;
    const std::size_t ord_wr_bytes = sizeof(double) * npq_size;
    const std::size_t threshold_int_bytes = sizeof(int) * threshold_size;
    const std::size_t threshold_offsets_int_bytes =
        sizeof(int) * static_cast<std::size_t>(dataset.p + 1);
    const std::size_t split_map_bytes =
        sizeof(int) *
        static_cast<std::size_t>(dataset.p) *
        static_cast<std::size_t>(dataset.n + 1);

    const std::size_t selected_int_bytes =
        sizeof(int) * root_batch_size_size;

    const std::size_t child_prefix_entries_size =
        root_batch_size_size *
        static_cast<std::size_t>(2) *
        static_cast<std::size_t>(dataset.p) *
        static_cast<std::size_t>(dataset.n);
    const std::size_t child_prefix_int_bytes =
        sizeof(int) * child_prefix_entries_size;
    const std::size_t child_prefix_double_bytes =
        sizeof(double) * child_prefix_entries_size;
    const std::size_t child_prefix_s_bytes =
        sizeof(double) * child_prefix_entries_size *
        static_cast<std::size_t>(dataset.q);

    const std::size_t root_double_bytes = sizeof(double) * threshold_size;
    const std::size_t root_int_bytes = sizeof(int) * threshold_size;

    const std::size_t feature_double_bytes =
        sizeof(double) * feature_node_jobs_size;
    const std::size_t feature_int_bytes =
        sizeof(int) * feature_node_jobs_size;

    const std::size_t node_double_bytes =
        sizeof(double) * node_jobs_size;
    const std::size_t node_int_bytes =
        sizeof(int) * node_jobs_size;

    const std::size_t batch_double_bytes =
        sizeof(double) * subtree_jobs_size;
    const std::size_t batch_int_bytes =
        sizeof(int) * subtree_jobs_size;

    const std::size_t side_entries_size =
        root_batch_size_size * static_cast<std::size_t>(2);
    const std::size_t side_double_bytes =
        sizeof(double) * side_entries_size;
    const std::size_t side_int_bytes =
        sizeof(int) * side_entries_size;

    double* d_w = nullptr;
    double* d_wr = nullptr;
    double* d_wnorm2 = nullptr;
    int* d_ranks = nullptr;
    int* d_sorted_obs = nullptr;
    int* d_split_pos_to_tidx = nullptr;
    int* d_ord_ranks = nullptr;
    double* d_ord_w = nullptr;
    double* d_ord_wr = nullptr;
    double* d_ord_wnorm2 = nullptr;
    int* d_child_pfx_count = nullptr;
    double* d_child_pfx_m = nullptr;
    double* d_child_pfx_Q = nullptr;
    double* d_child_pfx_s = nullptr;
    int* d_thresh_feature = nullptr;
    int* d_thresh_split_pos = nullptr;
    int* d_threshold_offsets = nullptr;
    int* d_selected_root_tidx = nullptr;

    double* d_root_left_loss = nullptr;
    double* d_root_right_loss = nullptr;
    int* d_root_valid = nullptr;

    double* d_feature_node_obj = nullptr;
    double* d_feature_node_sse = nullptr;
    int* d_feature_node_splits = nullptr;
    int* d_feature_node_grand_tidx = nullptr;
    double* d_feature_node_relaxed_obj = nullptr;

    double* d_node_obj = nullptr;
    double* d_node_sse = nullptr;
    int* d_node_splits = nullptr;
    int* d_node_grand_tidx = nullptr;
    double* d_node_relaxed_obj = nullptr;

    double* d_batch_obj = nullptr;
    double* d_batch_sse = nullptr;
    int* d_batch_splits = nullptr;
    int* d_batch_child_tidx = nullptr;
    int* d_batch_left_grand_tidx = nullptr;
    int* d_batch_right_grand_tidx = nullptr;
    double* d_batch_relaxed_obj = nullptr;

    double* d_side_best_obj = nullptr;
    double* d_side_best_sse = nullptr;
    int* d_side_best_splits = nullptr;
    int* d_side_best_child_tidx = nullptr;
    int* d_side_best_left_grand_tidx = nullptr;
    int* d_side_best_right_grand_tidx = nullptr;
    double* d_side_relaxed_obj = nullptr;

    try {
        auto depth3_phase_t0 = std::chrono::steady_clock::now();

        cuda_malloc_checked(&d_w, w_bytes, "cudaMalloc d_w");
        cuda_malloc_checked(&d_wr, wr_bytes, "cudaMalloc d_wr");
        cuda_malloc_checked(&d_wnorm2, w_bytes, "cudaMalloc d_wnorm2");
        cuda_malloc_checked(&d_ranks, ranks_bytes, "cudaMalloc d_ranks");
        cuda_malloc_checked(&d_sorted_obs, sorted_obs_bytes, "cudaMalloc d_sorted_obs");
        cuda_malloc_checked(&d_split_pos_to_tidx, split_map_bytes, "cudaMalloc d_split_pos_to_tidx");
        cuda_malloc_checked(&d_ord_ranks, ord_ranks_bytes, "cudaMalloc d_ord_ranks");
        cuda_malloc_checked(&d_ord_w, ord_scalar_bytes, "cudaMalloc d_ord_w");
        cuda_malloc_checked(&d_ord_wr, ord_wr_bytes, "cudaMalloc d_ord_wr");
        cuda_malloc_checked(&d_ord_wnorm2, ord_scalar_bytes, "cudaMalloc d_ord_wnorm2");
        cuda_malloc_checked(&d_child_pfx_count, child_prefix_int_bytes, "cudaMalloc d_child_pfx_count");
        cuda_malloc_checked(&d_child_pfx_m, child_prefix_double_bytes, "cudaMalloc d_child_pfx_m");
        cuda_malloc_checked(&d_child_pfx_Q, child_prefix_double_bytes, "cudaMalloc d_child_pfx_Q");
        cuda_malloc_checked(&d_child_pfx_s, child_prefix_s_bytes, "cudaMalloc d_child_pfx_s");
        cuda_malloc_checked(&d_thresh_feature, threshold_int_bytes, "cudaMalloc d_thresh_feature");
        cuda_malloc_checked(&d_thresh_split_pos, threshold_int_bytes, "cudaMalloc d_thresh_split_pos");
        cuda_malloc_checked(&d_threshold_offsets, threshold_offsets_int_bytes, "cudaMalloc d_threshold_offsets");
        cuda_malloc_checked(&d_selected_root_tidx, selected_int_bytes, "cudaMalloc d_selected_root_tidx");

        cuda_malloc_checked(&d_root_left_loss, root_double_bytes, "cudaMalloc d_root_left_loss");
        cuda_malloc_checked(&d_root_right_loss, root_double_bytes, "cudaMalloc d_root_right_loss");
        cuda_malloc_checked(&d_root_valid, root_int_bytes, "cudaMalloc d_root_valid");

        cuda_malloc_checked(&d_feature_node_obj, feature_double_bytes, "cudaMalloc d_feature_node_obj");
        cuda_malloc_checked(&d_feature_node_sse, feature_double_bytes, "cudaMalloc d_feature_node_sse");
        cuda_malloc_checked(&d_feature_node_splits, feature_int_bytes, "cudaMalloc d_feature_node_splits");
        cuda_malloc_checked(&d_feature_node_grand_tidx, feature_int_bytes, "cudaMalloc d_feature_node_grand_tidx");
        cuda_malloc_checked(&d_feature_node_relaxed_obj, feature_double_bytes, "cudaMalloc d_feature_node_relaxed_obj");

        cuda_malloc_checked(&d_node_obj, node_double_bytes, "cudaMalloc d_node_obj");
        cuda_malloc_checked(&d_node_sse, node_double_bytes, "cudaMalloc d_node_sse");
        cuda_malloc_checked(&d_node_splits, node_int_bytes, "cudaMalloc d_node_splits");
        cuda_malloc_checked(&d_node_grand_tidx, node_int_bytes, "cudaMalloc d_node_grand_tidx");
        cuda_malloc_checked(&d_node_relaxed_obj, node_double_bytes, "cudaMalloc d_node_relaxed_obj");

        cuda_malloc_checked(&d_batch_obj, batch_double_bytes, "cudaMalloc d_batch_obj");
        cuda_malloc_checked(&d_batch_sse, batch_double_bytes, "cudaMalloc d_batch_sse");
        cuda_malloc_checked(&d_batch_splits, batch_int_bytes, "cudaMalloc d_batch_splits");
        cuda_malloc_checked(&d_batch_child_tidx, batch_int_bytes, "cudaMalloc d_batch_child_tidx");
        cuda_malloc_checked(&d_batch_left_grand_tidx, batch_int_bytes, "cudaMalloc d_batch_left_grand_tidx");
        cuda_malloc_checked(&d_batch_right_grand_tidx, batch_int_bytes, "cudaMalloc d_batch_right_grand_tidx");
        cuda_malloc_checked(&d_batch_relaxed_obj, batch_double_bytes, "cudaMalloc d_batch_relaxed_obj");

        cuda_malloc_checked(&d_side_best_obj, side_double_bytes, "cudaMalloc d_side_best_obj");
        cuda_malloc_checked(&d_side_best_sse, side_double_bytes, "cudaMalloc d_side_best_sse");
        cuda_malloc_checked(&d_side_best_splits, side_int_bytes, "cudaMalloc d_side_best_splits");
        cuda_malloc_checked(&d_side_best_child_tidx, side_int_bytes, "cudaMalloc d_side_best_child_tidx");
        cuda_malloc_checked(&d_side_best_left_grand_tidx, side_int_bytes, "cudaMalloc d_side_best_left_grand_tidx");
        cuda_malloc_checked(&d_side_best_right_grand_tidx, side_int_bytes, "cudaMalloc d_side_best_right_grand_tidx");
        cuda_malloc_checked(&d_side_relaxed_obj, side_double_bytes, "cudaMalloc d_side_relaxed_obj");

        timing.cuda_alloc_ms +=
            depth3_ms_between(depth3_phase_t0, std::chrono::steady_clock::now());

        depth3_phase_t0 = std::chrono::steady_clock::now();

        check_cuda_status(cudaMemcpy(d_w, dataset.w.data(), w_bytes, cudaMemcpyHostToDevice), "cudaMemcpy d_w");
        check_cuda_status(cudaMemcpy(d_wr, dataset.wr.data(), wr_bytes, cudaMemcpyHostToDevice), "cudaMemcpy d_wr");
        check_cuda_status(cudaMemcpy(d_wnorm2, dataset.wnorm2.data(), w_bytes, cudaMemcpyHostToDevice), "cudaMemcpy d_wnorm2");
        check_cuda_status(cudaMemcpy(d_ranks, threshold_grid.ranks.data(), ranks_bytes, cudaMemcpyHostToDevice), "cudaMemcpy d_ranks");
        check_cuda_status(cudaMemcpy(d_sorted_obs, threshold_grid.sorted_obs.data(), sorted_obs_bytes, cudaMemcpyHostToDevice), "cudaMemcpy d_sorted_obs");
        check_cuda_status(cudaMemcpy(d_split_pos_to_tidx, threshold_grid.split_pos_to_tidx.data(), split_map_bytes, cudaMemcpyHostToDevice), "cudaMemcpy d_split_pos_to_tidx");
        check_cuda_status(cudaMemcpy(d_thresh_feature, threshold_grid.threshold_feature.data(), threshold_int_bytes, cudaMemcpyHostToDevice), "cudaMemcpy d_thresh_feature");
        check_cuda_status(cudaMemcpy(d_thresh_split_pos, threshold_grid.threshold_split_pos.data(), threshold_int_bytes, cudaMemcpyHostToDevice), "cudaMemcpy d_thresh_split_pos");
        check_cuda_status(cudaMemcpy(d_threshold_offsets, threshold_grid.threshold_offsets.data(), threshold_offsets_int_bytes, cudaMemcpyHostToDevice), "cudaMemcpy d_threshold_offsets");

        timing.h2d_static_ms +=
            depth3_ms_between(depth3_phase_t0, std::chrono::steady_clock::now());

        depth3_phase_t0 = std::chrono::steady_clock::now();

        constexpr int ORDERED_BLOCK_SIZE = 256;
        const dim3 ordered_grid(
            static_cast<unsigned int>(dataset.p),
            static_cast<unsigned int>((dataset.n + ORDERED_BLOCK_SIZE - 1) / ORDERED_BLOCK_SIZE));

        build_ordered_spectral_arrays_kernel<<<ordered_grid, ORDERED_BLOCK_SIZE>>>(
            dataset.n,
            dataset.p,
            dataset.q,
            d_sorted_obs,
            d_ranks,
            d_w,
            d_wr,
            d_wnorm2,
            d_ord_ranks,
            d_ord_w,
            d_ord_wr,
            d_ord_wnorm2);

        check_cuda_status(cudaGetLastError(), "build_ordered_spectral_arrays_kernel launch");
        check_cuda_status(cudaDeviceSynchronize(), "build_ordered_spectral_arrays_kernel synchronize");
        timing.ordered_arrays_ms +=
            depth3_ms_between(depth3_phase_t0, std::chrono::steady_clock::now());

        depth3_phase_t0 = std::chrono::steady_clock::now();

        compute_depth3_root_stats_kernel<<<num_thresholds, DEPTH3_BLOCK_SIZE>>>(
            d_w,
            d_wr,
            d_wnorm2,
            d_ranks,
            dataset.n,
            dataset.q,
            d_thresh_feature,
            d_thresh_split_pos,
            num_thresholds,
            nullptr,
            options.min_samples_leaf,
            options.min_weight_leaf,
            d_root_left_loss,
            d_root_right_loss,
            d_root_valid);

        check_cuda_status(cudaGetLastError(), "compute_depth3_root_stats_kernel launch");
        check_cuda_status(cudaDeviceSynchronize(), "compute_depth3_root_stats_kernel synchronize");
        timing.root_stats_kernel_ms +=
            depth3_ms_between(depth3_phase_t0, std::chrono::steady_clock::now());

        depth3_phase_t0 = std::chrono::steady_clock::now();

        std::vector<int> h_root_valid(threshold_size);
        std::vector<double> h_root_left_loss(threshold_size);
        std::vector<double> h_root_right_loss(threshold_size);

        check_cuda_status(cudaMemcpy(h_root_valid.data(), d_root_valid, root_int_bytes, cudaMemcpyDeviceToHost), "cudaMemcpy h_root_valid");
        check_cuda_status(cudaMemcpy(h_root_left_loss.data(), d_root_left_loss, root_double_bytes, cudaMemcpyDeviceToHost), "cudaMemcpy h_root_left_loss");
        check_cuda_status(cudaMemcpy(h_root_right_loss.data(), d_root_right_loss, root_double_bytes, cudaMemcpyDeviceToHost), "cudaMemcpy h_root_right_loss");

        timing.root_stats_d2h_ms +=
            depth3_ms_between(depth3_phase_t0, std::chrono::steady_clock::now());

        std::vector<unsigned char> root_evaluated(threshold_size, 0);
        std::vector<double> h_left_relaxed_bound(threshold_size, INFINITY);
        std::vector<double> h_right_relaxed_bound(threshold_size, INFINITY);

        auto evaluate_roots = [&](const std::vector<int>& roots) {
            const auto depth3_eval_call_t0 = std::chrono::steady_clock::now();
            auto depth3_eval_phase_t0 = depth3_eval_call_t0;
            ++timing.evaluate_roots_calls;

            std::vector<int> root_ids = roots;
            std::sort(root_ids.begin(), root_ids.end());
            root_ids.erase(
                std::unique(root_ids.begin(), root_ids.end()),
                root_ids.end());

            std::vector<int> pending;
            pending.reserve(root_ids.size());

            for (int root_tidx : root_ids) {
                if (root_tidx >= 0 &&
                    root_tidx < num_thresholds &&
                    root_evaluated[static_cast<std::size_t>(root_tidx)] == 0) {
                    pending.push_back(root_tidx);
                }
            }

            timing.evaluate_roots_filter_ms +=
                depth3_ms_between(depth3_eval_phase_t0, std::chrono::steady_clock::now());

            for (std::size_t offset = 0;
                 offset < pending.size();
                 offset += static_cast<std::size_t>(root_batch_size)) {
                ++timing.evaluate_root_batches;

                const int roots_in_batch =
                    static_cast<int>(
                        std::min<std::size_t>(
                            static_cast<std::size_t>(root_batch_size),
                            pending.size() - offset));

                std::vector<int> batch_roots(
                    pending.begin() + static_cast<std::ptrdiff_t>(offset),
                    pending.begin() + static_cast<std::ptrdiff_t>(offset + roots_in_batch));

                depth3_eval_phase_t0 = std::chrono::steady_clock::now();

                check_cuda_status(
                    cudaMemcpy(
                        d_selected_root_tidx,
                        batch_roots.data(),
                        sizeof(int) * static_cast<std::size_t>(roots_in_batch),
                        cudaMemcpyHostToDevice),
                    "cudaMemcpy d_selected_root_tidx");

                timing.selected_roots_h2d_ms +=
                    depth3_ms_between(depth3_eval_phase_t0, std::chrono::steady_clock::now());

                depth3_eval_phase_t0 = std::chrono::steady_clock::now();

                std::vector<double> side_best_obj(
                    static_cast<std::size_t>(roots_in_batch) * 2ULL,
                    INFINITY);
                std::vector<double> side_best_sse(
                    static_cast<std::size_t>(roots_in_batch) * 2ULL,
                    INFINITY);
                std::vector<int> side_best_splits(
                    static_cast<std::size_t>(roots_in_batch) * 2ULL,
                    0);
                std::vector<int> side_best_child_tidx(
                    static_cast<std::size_t>(roots_in_batch) * 2ULL,
                    -1);
                std::vector<int> side_best_left_grand_tidx(
                    static_cast<std::size_t>(roots_in_batch) * 2ULL,
                    -1);
                std::vector<int> side_best_right_grand_tidx(
                    static_cast<std::size_t>(roots_in_batch) * 2ULL,
                    -1);
                std::vector<double> side_relaxed_obj(
                    static_cast<std::size_t>(roots_in_batch) * 2ULL,
                    INFINITY);

                for (int local_root = 0;
                     local_root < roots_in_batch;
                     ++local_root) {

                    const int root_tidx =
                        batch_roots[static_cast<std::size_t>(local_root)];

                    const std::size_t left_idx =
                        static_cast<std::size_t>(local_root) * 2ULL;
                    const std::size_t right_idx = left_idx + 1ULL;

                    if (root_tidx >= 0 &&
                        root_tidx < num_thresholds &&
                        h_root_valid[static_cast<std::size_t>(root_tidx)] != 0) {

                        side_best_obj[left_idx] =
                            h_root_left_loss[static_cast<std::size_t>(root_tidx)];
                        side_best_sse[left_idx] = side_best_obj[left_idx];
                        side_relaxed_obj[left_idx] = side_best_obj[left_idx];

                        side_best_obj[right_idx] =
                            h_root_right_loss[static_cast<std::size_t>(root_tidx)];
                        side_best_sse[right_idx] = side_best_obj[right_idx];
                        side_relaxed_obj[right_idx] = side_best_obj[right_idx];
                    }
                }

                const std::size_t side_entries =
                    static_cast<std::size_t>(roots_in_batch) * 2ULL;

                check_cuda_status(cudaMemcpy(d_side_best_obj, side_best_obj.data(), sizeof(double) * side_entries, cudaMemcpyHostToDevice), "cudaMemcpy d_side_best_obj init");
                check_cuda_status(cudaMemcpy(d_side_best_sse, side_best_sse.data(), sizeof(double) * side_entries, cudaMemcpyHostToDevice), "cudaMemcpy d_side_best_sse init");
                check_cuda_status(cudaMemcpy(d_side_best_splits, side_best_splits.data(), sizeof(int) * side_entries, cudaMemcpyHostToDevice), "cudaMemcpy d_side_best_splits init");
                check_cuda_status(cudaMemcpy(d_side_best_child_tidx, side_best_child_tidx.data(), sizeof(int) * side_entries, cudaMemcpyHostToDevice), "cudaMemcpy d_side_best_child_tidx init");
                check_cuda_status(cudaMemcpy(d_side_best_left_grand_tidx, side_best_left_grand_tidx.data(), sizeof(int) * side_entries, cudaMemcpyHostToDevice), "cudaMemcpy d_side_best_left_grand_tidx init");
                check_cuda_status(cudaMemcpy(d_side_best_right_grand_tidx, side_best_right_grand_tidx.data(), sizeof(int) * side_entries, cudaMemcpyHostToDevice), "cudaMemcpy d_side_best_right_grand_tidx init");
                check_cuda_status(cudaMemcpy(d_side_relaxed_obj, side_relaxed_obj.data(), sizeof(double) * side_entries, cudaMemcpyHostToDevice), "cudaMemcpy d_side_relaxed_obj init");

                timing.side_init_h2d_ms +=
                    depth3_ms_between(depth3_eval_phase_t0, std::chrono::steady_clock::now());

                depth3_eval_phase_t0 = std::chrono::steady_clock::now();

                const int prefix_jobs = roots_in_batch * 2 * dataset.p;
                build_depth3_child_prefix_selected_kernel<<<prefix_jobs, DEPTH3_PREFIX_BLOCK_SIZE>>>(
                    dataset.n,
                    dataset.p,
                    dataset.q,
                    d_selected_root_tidx,
                    roots_in_batch,
                    d_thresh_feature,
                    d_thresh_split_pos,
                    num_thresholds,
                    d_root_valid,
                    d_ord_ranks,
                    d_ord_w,
                    d_ord_wr,
                    d_ord_wnorm2,
                    d_child_pfx_count,
                    d_child_pfx_m,
                    d_child_pfx_Q,
                    d_child_pfx_s);

                check_cuda_status(cudaGetLastError(), "build_depth3_child_prefix_selected_kernel launch");
                check_cuda_status(cudaDeviceSynchronize(), "build_depth3_child_prefix_selected_kernel synchronize");
                timing.prefix_kernel_ms +=
                    depth3_ms_between(depth3_eval_phase_t0, std::chrono::steady_clock::now());

                depth3_eval_phase_t0 = std::chrono::steady_clock::now();

                const dim3 cuda3style_grid(
                    static_cast<unsigned int>(dataset.p),
                    static_cast<unsigned int>(2),
                    static_cast<unsigned int>(roots_in_batch));

                score_nested_subtrees_kernel<<<
                    cuda3style_grid,
                    DEPTH3_CUDA3_BLOCK>>>(
                    d_threshold_offsets,
                    d_ord_ranks,
                    d_ord_w,
                    d_ord_wr,
                    d_ord_wnorm2,
                    d_child_pfx_count,
                    d_child_pfx_m,
                    d_child_pfx_Q,
                    d_child_pfx_s,
                    dataset.n,
                    dataset.p,
                    dataset.q,
                    d_thresh_feature,
                    d_thresh_split_pos,
                    num_thresholds,
                    d_selected_root_tidx,
                    roots_in_batch,
                    lambda_eff,
                    options.min_samples_leaf,
                    options.min_weight_leaf,
                    d_root_valid,
                    d_batch_obj,
                    d_batch_sse,
                    d_batch_splits,
                    d_batch_child_tidx,
                    d_batch_left_grand_tidx,
                    d_batch_right_grand_tidx,
                    d_batch_relaxed_obj);

                check_cuda_status(
                    cudaGetLastError(),
                    "score_nested_subtrees_kernel launch");
                check_cuda_status(
                    cudaDeviceSynchronize(),
                    "score_nested_subtrees_kernel synchronize");
                timing.subtree_kernel_ms +=
                    depth3_ms_between(depth3_eval_phase_t0, std::chrono::steady_clock::now());

                depth3_eval_phase_t0 = std::chrono::steady_clock::now();

                update_depth3_side_best_from_tile_kernel<<<
                    roots_in_batch * 2,
                    DEPTH3_BLOCK_SIZE>>>(
                    roots_in_batch,
                    dataset.p,
                    d_batch_obj,
                    d_batch_sse,
                    d_batch_splits,
                    d_batch_child_tidx,
                    d_batch_left_grand_tidx,
                    d_batch_right_grand_tidx,
                    d_batch_relaxed_obj,
                    d_side_best_obj,
                    d_side_best_sse,
                    d_side_best_splits,
                    d_side_best_child_tidx,
                    d_side_best_left_grand_tidx,
                    d_side_best_right_grand_tidx,
                    d_side_relaxed_obj);

                check_cuda_status(
                    cudaGetLastError(),
                    "update_depth3_side_best_from_tile_kernel launch");
                check_cuda_status(
                    cudaDeviceSynchronize(),
                    "update_depth3_side_best_from_tile_kernel synchronize");
                timing.side_reduce_kernel_ms +=
                    depth3_ms_between(depth3_eval_phase_t0, std::chrono::steady_clock::now());

                ++search_diag.num_child_tiles;

                depth3_eval_phase_t0 = std::chrono::steady_clock::now();

                check_cuda_status(cudaMemcpy(side_best_obj.data(), d_side_best_obj, sizeof(double) * side_entries, cudaMemcpyDeviceToHost), "cudaMemcpy side_best_obj final");
                check_cuda_status(cudaMemcpy(side_best_sse.data(), d_side_best_sse, sizeof(double) * side_entries, cudaMemcpyDeviceToHost), "cudaMemcpy side_best_sse final");
                check_cuda_status(cudaMemcpy(side_best_splits.data(), d_side_best_splits, sizeof(int) * side_entries, cudaMemcpyDeviceToHost), "cudaMemcpy side_best_splits final");
                check_cuda_status(cudaMemcpy(side_best_child_tidx.data(), d_side_best_child_tidx, sizeof(int) * side_entries, cudaMemcpyDeviceToHost), "cudaMemcpy side_best_child_tidx final");
                check_cuda_status(cudaMemcpy(side_best_left_grand_tidx.data(), d_side_best_left_grand_tidx, sizeof(int) * side_entries, cudaMemcpyDeviceToHost), "cudaMemcpy side_best_left_grand_tidx final");
                check_cuda_status(cudaMemcpy(side_best_right_grand_tidx.data(), d_side_best_right_grand_tidx, sizeof(int) * side_entries, cudaMemcpyDeviceToHost), "cudaMemcpy side_best_right_grand_tidx final");
                check_cuda_status(cudaMemcpy(side_relaxed_obj.data(), d_side_relaxed_obj, sizeof(double) * side_entries, cudaMemcpyDeviceToHost), "cudaMemcpy side_relaxed_obj final");
                ++search_diag.num_tile_host_downloads;

                timing.side_d2h_ms +=
                    depth3_ms_between(depth3_eval_phase_t0, std::chrono::steady_clock::now());

                depth3_eval_phase_t0 = std::chrono::steady_clock::now();

                for (int local_root = 0;
                     local_root < roots_in_batch;
                     ++local_root) {

                    const int root_tidx =
                        batch_roots[static_cast<std::size_t>(local_root)];

                    if (root_tidx < 0 || root_tidx >= num_thresholds) {
                        continue;
                    }

                    const std::size_t left_idx =
                        static_cast<std::size_t>(local_root) * 2ULL;
                    const std::size_t right_idx = left_idx + 1ULL;

                    if (h_root_valid[static_cast<std::size_t>(root_tidx)] == 0) {
                        h_left_relaxed_bound[static_cast<std::size_t>(root_tidx)] = INFINITY;
                        h_right_relaxed_bound[static_cast<std::size_t>(root_tidx)] = INFINITY;
                        continue;
                    }

                    h_left_relaxed_bound[static_cast<std::size_t>(root_tidx)] =
                        side_relaxed_obj[left_idx];
                    h_right_relaxed_bound[static_cast<std::size_t>(root_tidx)] =
                        side_relaxed_obj[right_idx];

                    if (!std::isfinite(side_best_obj[left_idx]) ||
                        !std::isfinite(side_best_obj[right_idx])) {
                        continue;
                    }

                    const double weighted_sse =
                        side_best_sse[left_idx] + side_best_sse[right_idx];
                    const int num_splits =
                        1 + side_best_splits[left_idx] + side_best_splits[right_idx];
                    const double objective =
                        weighted_sse + lambda_eff * static_cast<double>(num_splits);

                    if (objective < best.objective) {
                        best.objective = objective;
                        best.weighted_sse = weighted_sse;
                        best.num_splits = num_splits;

                        best.root_split.feature =
                            threshold_grid.threshold_feature[static_cast<std::size_t>(root_tidx)];
                        best.root_split.threshold =
                            threshold_grid.threshold_value[static_cast<std::size_t>(root_tidx)];

                        const int left_child_tidx = side_best_child_tidx[left_idx];
                        const int right_child_tidx = side_best_child_tidx[right_idx];
                        const int ll_tidx = side_best_left_grand_tidx[left_idx];
                        const int lr_tidx = side_best_right_grand_tidx[left_idx];
                        const int rl_tidx = side_best_left_grand_tidx[right_idx];
                        const int rr_tidx = side_best_right_grand_tidx[right_idx];

                        if (left_child_tidx >= 0) {
                            best.left_split.feature =
                                threshold_grid.threshold_feature[static_cast<std::size_t>(left_child_tidx)];
                            best.left_split.threshold =
                                threshold_grid.threshold_value[static_cast<std::size_t>(left_child_tidx)];
                        } else {
                            best.left_split = Split{};
                        }

                        if (right_child_tidx >= 0) {
                            best.right_split.feature =
                                threshold_grid.threshold_feature[static_cast<std::size_t>(right_child_tidx)];
                            best.right_split.threshold =
                                threshold_grid.threshold_value[static_cast<std::size_t>(right_child_tidx)];
                        } else {
                            best.right_split = Split{};
                        }

                        if (ll_tidx >= 0) {
                            best.ll_split.feature =
                                threshold_grid.threshold_feature[static_cast<std::size_t>(ll_tidx)];
                            best.ll_split.threshold =
                                threshold_grid.threshold_value[static_cast<std::size_t>(ll_tidx)];
                        } else {
                            best.ll_split = Split{};
                        }

                        if (lr_tidx >= 0) {
                            best.lr_split.feature =
                                threshold_grid.threshold_feature[static_cast<std::size_t>(lr_tidx)];
                            best.lr_split.threshold =
                                threshold_grid.threshold_value[static_cast<std::size_t>(lr_tidx)];
                        } else {
                            best.lr_split = Split{};
                        }

                        if (rl_tidx >= 0) {
                            best.rl_split.feature =
                                threshold_grid.threshold_feature[static_cast<std::size_t>(rl_tidx)];
                            best.rl_split.threshold =
                                threshold_grid.threshold_value[static_cast<std::size_t>(rl_tidx)];
                        } else {
                            best.rl_split = Split{};
                        }

                        if (rr_tidx >= 0) {
                            best.rr_split.feature =
                                threshold_grid.threshold_feature[static_cast<std::size_t>(rr_tidx)];
                            best.rr_split.threshold =
                                threshold_grid.threshold_value[static_cast<std::size_t>(rr_tidx)];
                        } else {
                            best.rr_split = Split{};
                        }
                    }
                }

                timing.host_batch_reduce_ms +=
                    depth3_ms_between(depth3_eval_phase_t0, std::chrono::steady_clock::now());

                for (int root_tidx : batch_roots) {
                    root_evaluated[static_cast<std::size_t>(root_tidx)] = 1;
                }

                search_diag.num_evaluated_roots += roots_in_batch;
                search_diag.num_evaluated_subtrees += roots_in_batch * 2 * num_thresholds;
            }

            timing.evaluate_roots_total_ms +=
                depth3_ms_between(depth3_eval_call_t0, std::chrono::steady_clock::now());
        };

#if DEPTH3_SCOUT_ROOTS > 0 || DEPTH3_SCOUT_PER_FEATURE > 0
        {
            const auto depth3_scout_t0_ost13 =
                std::chrono::steady_clock::now();

            auto root_stump_score = [&](int root_tidx) -> double {
                if (root_tidx < 0 || root_tidx >= num_thresholds) {
                    return INFINITY;
                }

                const std::size_t idx =
                    static_cast<std::size_t>(root_tidx);

                if (h_root_valid[idx] == 0) {
                    return INFINITY;
                }

                const double left = h_root_left_loss[idx];
                const double right = h_root_right_loss[idx];

                if (!std::isfinite(left) || !std::isfinite(right)) {
                    return INFINITY;
                }

                return left + right + lambda_eff;
            };

            std::vector<std::pair<double, int>> global_candidates;
            global_candidates.reserve(threshold_size);

            for (int root_tidx = 0;
                 root_tidx < num_thresholds;
                 ++root_tidx) {

                const double score = root_stump_score(root_tidx);

                if (std::isfinite(score)) {
                    global_candidates.emplace_back(score, root_tidx);
                }
            }

            std::sort(
                global_candidates.begin(),
                global_candidates.end(),
                [](const auto& a, const auto& b) {
                    if (a.first != b.first) {
                        return a.first < b.first;
                    }
                    return a.second < b.second;
                });

            std::vector<int> scout_roots;
            scout_roots.reserve(
                static_cast<std::size_t>(
                    std::max(0, DEPTH3_SCOUT_ROOTS)) +
                static_cast<std::size_t>(
                    std::max(0, DEPTH3_SCOUT_PER_FEATURE)) *
                    static_cast<std::size_t>(dataset.p));

#if DEPTH3_SCOUT_ROOTS > 0
            const int global_scout_limit =
                std::min<int>(
                    DEPTH3_SCOUT_ROOTS,
                    static_cast<int>(global_candidates.size()));

            for (int i = 0; i < global_scout_limit; ++i) {
                scout_roots.push_back(
                    global_candidates[static_cast<std::size_t>(i)].second);
            }
#endif

#if DEPTH3_SCOUT_PER_FEATURE > 0
            for (int f = 0; f < dataset.p; ++f) {
                const int begin =
                    threshold_grid.threshold_offsets[
                        static_cast<std::size_t>(f)];
                const int end =
                    threshold_grid.threshold_offsets[
                        static_cast<std::size_t>(f + 1)];

                std::vector<std::pair<double, int>> feature_candidates;
                feature_candidates.reserve(
                    static_cast<std::size_t>(std::max(0, end - begin)));

                for (int root_tidx = begin;
                     root_tidx < end;
                     ++root_tidx) {

                    const double score = root_stump_score(root_tidx);

                    if (std::isfinite(score)) {
                        feature_candidates.emplace_back(score, root_tidx);
                    }
                }

                std::sort(
                    feature_candidates.begin(),
                    feature_candidates.end(),
                    [](const auto& a, const auto& b) {
                        if (a.first != b.first) {
                            return a.first < b.first;
                        }
                        return a.second < b.second;
                    });

                const int per_feature_limit =
                    std::min<int>(
                        DEPTH3_SCOUT_PER_FEATURE,
                        static_cast<int>(feature_candidates.size()));

                for (int i = 0; i < per_feature_limit; ++i) {
                    scout_roots.push_back(
                        feature_candidates[static_cast<std::size_t>(i)].second);
                }
            }
#endif

            timing.scout_roots_requested += scout_roots.size();

            std::sort(scout_roots.begin(), scout_roots.end());
            scout_roots.erase(
                std::unique(scout_roots.begin(), scout_roots.end()),
                scout_roots.end());

            timing.scout_roots_unique += scout_roots.size();

            if (!scout_roots.empty()) {
                evaluate_roots(scout_roots);
            }

            timing.scout_roots_ms +=
                depth3_ms_between(
                    depth3_scout_t0_ost13,
                    std::chrono::steady_clock::now());
        }
#endif

        const auto depth3_search_t0_ost10 = std::chrono::steady_clock::now();

        std::vector<RootIntervalWorkDepth3> frontier;
        frontier.reserve(static_cast<std::size_t>(dataset.p));

        for (int f = 0; f < dataset.p; ++f) {
            const int begin =
                threshold_grid.threshold_offsets[static_cast<std::size_t>(f)];
            const int end =
                threshold_grid.threshold_offsets[static_cast<std::size_t>(f + 1)];

            if (begin < end) {
                frontier.push_back(RootIntervalWorkDepth3{begin, end - 1});
            }
        }

        const auto depth3_warm_t0_ost8 = std::chrono::steady_clock::now();

        WarmStartDiagnostics warm_diag =
            maybe_improve_with_warm_start_depth3(
                dataset,
                threshold_grid.thresholds_by_feature,
                warm_start,
                lambda_eff,
                options.min_samples_leaf,
                options.min_weight_leaf,
                &best);

        timing.warm_start_ms +=
            depth3_ms_between(depth3_warm_t0_ost8, std::chrono::steady_clock::now());

        while (!frontier.empty()) {
            std::vector<int> endpoint_roots;
            endpoint_roots.reserve(frontier.size() * 2ULL);

            for (const RootIntervalWorkDepth3& work : frontier) {
                endpoint_roots.push_back(work.lo);
                endpoint_roots.push_back(work.hi);
            }

            evaluate_roots(endpoint_roots);

            std::vector<RootIntervalWorkDepth3> active;
            active.reserve(frontier.size());

            const double prune_eps =
                1e-12 * std::max(1.0, std::abs(best.objective));

            for (const RootIntervalWorkDepth3& work : frontier) {
                const double interval_bound =
                    lambda_eff +
                    h_left_relaxed_bound[static_cast<std::size_t>(work.lo)] +
                    h_right_relaxed_bound[static_cast<std::size_t>(work.hi)];

                if (std::isfinite(interval_bound) &&
                    interval_bound >= best.objective + prune_eps) {

                    int skipped = 0;
                    for (int root_tidx = work.lo;
                         root_tidx <= work.hi;
                         ++root_tidx) {
                        if (root_evaluated[static_cast<std::size_t>(root_tidx)] == 0) {
                            ++skipped;
                        }
                    }

                    search_diag.num_pruned_nodes += skipped;
                    continue;
                }

                if (work.hi - work.lo <= 1) {
                    continue;
                }

                active.push_back(work);
            }

            if (active.empty()) {
                break;
            }

            std::vector<int> mid_roots;
            mid_roots.reserve(active.size());

            for (const RootIntervalWorkDepth3& work : active) {
                const int mid = work.lo + (work.hi - work.lo) / 2;
                mid_roots.push_back(mid);
            }

            evaluate_roots(mid_roots);

            std::vector<RootIntervalWorkDepth3> next_frontier;
            next_frontier.reserve(active.size() * 2ULL);

            for (const RootIntervalWorkDepth3& work : active) {
                const int mid = work.lo + (work.hi - work.lo) / 2;

                if (mid > work.lo) {
                    next_frontier.push_back(RootIntervalWorkDepth3{work.lo, mid});
                }

                if (mid < work.hi) {
                    next_frontier.push_back(RootIntervalWorkDepth3{mid, work.hi});
                }
            }

            frontier.swap(next_frontier);
        }

        timing.search_total_ms +=
            depth3_ms_between(depth3_search_t0_ost10, std::chrono::steady_clock::now());

        auto depth3_free_t0 = std::chrono::steady_clock::now();

        cudaFree(d_w);
        cudaFree(d_wr);
        cudaFree(d_wnorm2);
        cudaFree(d_ranks);
        cudaFree(d_sorted_obs);
        cudaFree(d_split_pos_to_tidx);
        cudaFree(d_ord_ranks);
        cudaFree(d_ord_w);
        cudaFree(d_ord_wr);
        cudaFree(d_ord_wnorm2);
        cudaFree(d_child_pfx_count);
        cudaFree(d_child_pfx_m);
        cudaFree(d_child_pfx_Q);
        cudaFree(d_child_pfx_s);
        cudaFree(d_thresh_feature);
        cudaFree(d_thresh_split_pos);
        cudaFree(d_threshold_offsets);
        cudaFree(d_selected_root_tidx);
        cudaFree(d_root_left_loss);
        cudaFree(d_root_right_loss);
        cudaFree(d_root_valid);
        cudaFree(d_feature_node_obj);
        cudaFree(d_feature_node_sse);
        cudaFree(d_feature_node_splits);
        cudaFree(d_feature_node_grand_tidx);
        cudaFree(d_feature_node_relaxed_obj);
        cudaFree(d_node_obj);
        cudaFree(d_node_sse);
        cudaFree(d_node_splits);
        cudaFree(d_node_grand_tidx);
        cudaFree(d_node_relaxed_obj);
        cudaFree(d_batch_obj);
        cudaFree(d_batch_sse);
        cudaFree(d_batch_splits);
        cudaFree(d_batch_child_tidx);
        cudaFree(d_batch_left_grand_tidx);
        cudaFree(d_batch_right_grand_tidx);
        cudaFree(d_batch_relaxed_obj);
        cudaFree(d_side_best_obj);
        cudaFree(d_side_best_sse);
        cudaFree(d_side_best_splits);
        cudaFree(d_side_best_child_tidx);
        cudaFree(d_side_best_left_grand_tidx);
        cudaFree(d_side_best_right_grand_tidx);
        cudaFree(d_side_relaxed_obj);

        d_w = nullptr;
        d_wr = nullptr;
        d_wnorm2 = nullptr;
        d_ranks = nullptr;
        d_sorted_obs = nullptr;
        d_split_pos_to_tidx = nullptr;
        d_ord_ranks = nullptr;
        d_ord_w = nullptr;
        d_ord_wr = nullptr;
        d_ord_wnorm2 = nullptr;
        d_child_pfx_count = nullptr;
        d_child_pfx_m = nullptr;
        d_child_pfx_Q = nullptr;
        d_child_pfx_s = nullptr;
        d_thresh_feature = nullptr;
        d_thresh_split_pos = nullptr;
        d_selected_root_tidx = nullptr;
        d_root_left_loss = nullptr;
        d_root_right_loss = nullptr;
        d_root_valid = nullptr;
        d_feature_node_obj = nullptr;
        d_feature_node_sse = nullptr;
        d_feature_node_splits = nullptr;
        d_feature_node_grand_tidx = nullptr;
        d_feature_node_relaxed_obj = nullptr;
        d_node_obj = nullptr;
        d_node_sse = nullptr;
        d_node_splits = nullptr;
        d_node_grand_tidx = nullptr;
        d_node_relaxed_obj = nullptr;
        d_batch_obj = nullptr;
        d_batch_sse = nullptr;
        d_batch_splits = nullptr;
        d_batch_child_tidx = nullptr;
        d_batch_left_grand_tidx = nullptr;
        d_batch_right_grand_tidx = nullptr;
        d_batch_relaxed_obj = nullptr;
        d_side_best_obj = nullptr;
        d_side_best_sse = nullptr;
        d_side_best_splits = nullptr;
        d_side_best_child_tidx = nullptr;
        d_side_best_left_grand_tidx = nullptr;
        d_side_best_right_grand_tidx = nullptr;
        d_side_relaxed_obj = nullptr;

        timing.cuda_free_ms +=
            depth3_ms_between(depth3_free_t0, std::chrono::steady_clock::now());

        auto depth3_result_t0 = std::chrono::steady_clock::now();

        const double runtime_ms_before_result =
            depth3_ms_between(t0, depth3_result_t0);

        SolveResult result =
            solve_nested_from_best(
                dataset,
                options,
                best,
                BackendMode::CUDA,
                runtime_ms_before_result,
                warm_diag,
                search_diag);

        result.gpu_memory_bytes =
            w_bytes +
            wr_bytes +
            w_bytes +
            ranks_bytes +
            sorted_obs_bytes +
            split_map_bytes +
            ord_ranks_bytes +
            ord_scalar_bytes +
            ord_wr_bytes +
            ord_scalar_bytes +
            threshold_int_bytes +
            threshold_int_bytes +
            threshold_offsets_int_bytes +
            selected_int_bytes +
            child_prefix_int_bytes +
            child_prefix_double_bytes +
            child_prefix_double_bytes +
            child_prefix_s_bytes +
            root_double_bytes +
            root_double_bytes +
            root_int_bytes +
            feature_double_bytes +
            feature_double_bytes +
            feature_int_bytes +
            feature_int_bytes +
            feature_double_bytes +
            node_double_bytes +
            node_double_bytes +
            node_int_bytes +
            node_int_bytes +
            node_double_bytes +
            batch_double_bytes +
            batch_double_bytes +
            batch_int_bytes +
            batch_int_bytes +
            batch_int_bytes +
            batch_int_bytes +
            batch_double_bytes +
            side_double_bytes +
            side_double_bytes +
            side_int_bytes +
            side_int_bytes +
            side_int_bytes +
            side_int_bytes +
            side_double_bytes;

        timing.result_build_ms +=
            depth3_ms_between(depth3_result_t0, std::chrono::steady_clock::now());

        result.runtime_ms =
            depth3_ms_between(t0, std::chrono::steady_clock::now());

        result.preprocessing_ms = timing.host_prepare_ms;
        result.gpu_solve_ms =
            timing.cuda_alloc_ms +
            timing.h2d_static_ms +
            timing.ordered_arrays_ms +
            timing.root_stats_kernel_ms +
            timing.root_stats_d2h_ms +
            timing.search_total_ms;
        result.postprocess_ms =
            timing.warm_start_ms +
            timing.cuda_free_ms +
            timing.result_build_ms;

        if (options.verbose) {
            print_depth3_timing(timing, search_diag);
        }

        return result;

    } catch (...) {
        if (d_w) cudaFree(d_w);
        if (d_wr) cudaFree(d_wr);
        if (d_wnorm2) cudaFree(d_wnorm2);
        if (d_ranks) cudaFree(d_ranks);
        if (d_sorted_obs) cudaFree(d_sorted_obs);
        if (d_split_pos_to_tidx) cudaFree(d_split_pos_to_tidx);
        if (d_ord_ranks) cudaFree(d_ord_ranks);
        if (d_ord_w) cudaFree(d_ord_w);
        if (d_ord_wr) cudaFree(d_ord_wr);
        if (d_ord_wnorm2) cudaFree(d_ord_wnorm2);
        if (d_child_pfx_count) cudaFree(d_child_pfx_count);
        if (d_child_pfx_m) cudaFree(d_child_pfx_m);
        if (d_child_pfx_Q) cudaFree(d_child_pfx_Q);
        if (d_child_pfx_s) cudaFree(d_child_pfx_s);
        if (d_thresh_feature) cudaFree(d_thresh_feature);
        if (d_thresh_split_pos) cudaFree(d_thresh_split_pos);
        if (d_threshold_offsets) cudaFree(d_threshold_offsets);
        if (d_selected_root_tidx) cudaFree(d_selected_root_tidx);
        if (d_root_left_loss) cudaFree(d_root_left_loss);
        if (d_root_right_loss) cudaFree(d_root_right_loss);
        if (d_root_valid) cudaFree(d_root_valid);
        if (d_feature_node_obj) cudaFree(d_feature_node_obj);
        if (d_feature_node_sse) cudaFree(d_feature_node_sse);
        if (d_feature_node_splits) cudaFree(d_feature_node_splits);
        if (d_feature_node_grand_tidx) cudaFree(d_feature_node_grand_tidx);
        if (d_feature_node_relaxed_obj) cudaFree(d_feature_node_relaxed_obj);
        if (d_node_obj) cudaFree(d_node_obj);
        if (d_node_sse) cudaFree(d_node_sse);
        if (d_node_splits) cudaFree(d_node_splits);
        if (d_node_grand_tidx) cudaFree(d_node_grand_tidx);
        if (d_node_relaxed_obj) cudaFree(d_node_relaxed_obj);
        if (d_batch_obj) cudaFree(d_batch_obj);
        if (d_batch_sse) cudaFree(d_batch_sse);
        if (d_batch_splits) cudaFree(d_batch_splits);
        if (d_batch_child_tidx) cudaFree(d_batch_child_tidx);
        if (d_batch_left_grand_tidx) cudaFree(d_batch_left_grand_tidx);
        if (d_batch_right_grand_tidx) cudaFree(d_batch_right_grand_tidx);
        if (d_batch_relaxed_obj) cudaFree(d_batch_relaxed_obj);
        if (d_side_best_obj) cudaFree(d_side_best_obj);
        if (d_side_best_sse) cudaFree(d_side_best_sse);
        if (d_side_best_splits) cudaFree(d_side_best_splits);
        if (d_side_best_child_tidx) cudaFree(d_side_best_child_tidx);
        if (d_side_best_left_grand_tidx) cudaFree(d_side_best_left_grand_tidx);
        if (d_side_best_right_grand_tidx) cudaFree(d_side_best_right_grand_tidx);
        if (d_side_relaxed_obj) cudaFree(d_side_relaxed_obj);
        throw;
    }
}

SolveResult solve_nested_regression_gpu(
    const Dataset& dataset_input,
    const std::optional<WarmStartTree>& warm_start,
    double lambda,
    int min_samples_leaf,
    double min_weight_leaf,
    bool use_amb_freeleaf_lb,
    bool use_pretree_freeleaf_lb,
    bool use_amb_leaf_mean_lb,
    bool diag_amb_leaf_mean) {

    (void)use_amb_freeleaf_lb;
    (void)use_pretree_freeleaf_lb;
    (void)use_amb_leaf_mean_lb;
    (void)diag_amb_leaf_mean;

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

    return solve_nested_weighted_tree_gpu(
        dataset,
        warm_start,
        options);
}

}

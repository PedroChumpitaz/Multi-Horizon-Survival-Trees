#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

#include "types.h"

namespace survtree {

struct LeafAgg {
    int count;
    double m;
    double Q;
    double s[MAX_Q];
};

struct SurvivalCurveAgg {
    int count;
    double W[MAX_Q];
    double R[MAX_Q];
    double Q[MAX_Q];
};

__host__ __device__
inline SurvivalCurveAgg zero_survival_curve_agg() {
    SurvivalCurveAgg a;
    a.count = 0;

    #pragma unroll
    for (int k = 0; k < MAX_Q; ++k) {
        a.W[k] = 0.0;
        a.R[k] = 0.0;
        a.Q[k] = 0.0;
    }

    return a;
}

__host__ __device__
inline void clear_survival_curve_agg(SurvivalCurveAgg* a) {
    if (a == nullptr) {
        return;
    }

    *a = zero_survival_curve_agg();
}

__host__ __device__
inline SurvivalCurveAgg add_survival_curve_aggs(
    const SurvivalCurveAgg& a,
    const SurvivalCurveAgg& b,
    int K) {

    SurvivalCurveAgg out = zero_survival_curve_agg();
    out.count = a.count + b.count;

    #pragma unroll
    for (int k = 0; k < MAX_Q; ++k) {
        if (k < K) {
            out.W[k] = a.W[k] + b.W[k];
            out.R[k] = a.R[k] + b.R[k];
            out.Q[k] = a.Q[k] + b.Q[k];
        }
    }

    return out;
}

__host__ __device__
inline SurvivalCurveAgg sub_survival_curve_aggs(
    const SurvivalCurveAgg& a,
    const SurvivalCurveAgg& b,
    int K) {

    SurvivalCurveAgg out = zero_survival_curve_agg();
    out.count = a.count - b.count;

    #pragma unroll
    for (int k = 0; k < MAX_Q; ++k) {
        if (k < K) {
            out.W[k] = a.W[k] - b.W[k];
            out.R[k] = a.R[k] - b.R[k];
            out.Q[k] = a.Q[k] - b.Q[k];

            if (out.W[k] < 0.0 && out.W[k] > -1e-12) out.W[k] = 0.0;
            if (out.R[k] < 0.0 && out.R[k] > -1e-12) out.R[k] = 0.0;
            if (out.Q[k] < 0.0 && out.Q[k] > -1e-12) out.Q[k] = 0.0;
        }
    }

    if (out.count == 0) {
        clear_survival_curve_agg(&out);
    }

    return out;
}

__host__ __device__
inline void add_survival_observation_to_agg(
    SurvivalCurveAgg* agg,
    int obs,
    int K,
    const double* survival_z,
    const double* survival_w) {

    agg->count += 1;

    #pragma unroll
    for (int k = 0; k < MAX_Q; ++k) {
        if (k < K) {
            const std::size_t idx =
                static_cast<std::size_t>(obs) * static_cast<std::size_t>(K) +
                static_cast<std::size_t>(k);

            const double w = survival_w[idx];
            const double z = survival_z[idx];

            agg->W[k] += w;
            agg->R[k] += w * z;
            agg->Q[k] += w * z * z;
        }
    }
}

__host__ __device__
inline double survival_curve_total_weight(
    const SurvivalCurveAgg& agg,
    int K) {

    double total = 0.0;

    #pragma unroll
    for (int k = 0; k < MAX_Q; ++k) {
        if (k < K) {
            total += agg.W[k];
        }
    }

    return total;
}

__host__ __device__
inline bool feasible_survival_curve_agg(
    const SurvivalCurveAgg& agg,
    int K,
    int min_samples_leaf,
    double min_weight_leaf = 0.0) {

    return K > 0 && K <= MAX_Q &&
           agg.count >= min_samples_leaf &&
           survival_curve_total_weight(agg, K) > 0.0 &&
           survival_curve_total_weight(agg, K) >= min_weight_leaf;
}

__host__ __device__
inline double survival_time_weight(
    const double* alpha,
    int k) {

    return alpha == nullptr ? 1.0 : alpha[k];
}

__host__ __device__
inline double survival_unconstrained_leaf_loss(
    const SurvivalCurveAgg& agg,
    int K,
    const double* alpha) {

    if (K <= 0 || K > MAX_Q) {
        return INFINITY;
    }

    double loss = 0.0;

    #pragma unroll
    for (int k = 0; k < MAX_Q; ++k) {
        if (k < K) {
            const double a = survival_time_weight(alpha, k);

            if (!(a > 0.0) || !(a == a && a != INFINITY && a != -INFINITY)) {
                return INFINITY;
            }

            if (agg.W[k] > 0.0) {
                loss += a *
                    (agg.Q[k] - agg.R[k] * agg.R[k] / agg.W[k]);
            }
        }
    }

    if (loss < 0.0 && loss > -1e-9) {
        loss = 0.0;
    }

    return loss;
}

__host__ __device__
inline double survival_unconstrained_leaf_curve(
    const SurvivalCurveAgg& agg,
    int K,
    const double* alpha,
    double* fitted) {

    if (K <= 0 || K > MAX_Q || fitted == nullptr) {
        return INFINITY;
    }

    for (int k = 0; k < K; ++k) {
        fitted[k] = agg.W[k] > 0.0 ? agg.R[k] / agg.W[k] : 0.0;
    }

    return survival_unconstrained_leaf_loss(agg, K, alpha);
}

__host__ __device__
inline double survival_monotone_leaf_curve_pava(
    const SurvivalCurveAgg& agg,
    int K,
    const double* alpha,
    double* fitted) {

    if (K <= 0 || K > MAX_Q || fitted == nullptr) {
        return INFINITY;
    }

    int active_index[MAX_Q];
    int block_start[MAX_Q];
    int block_end[MAX_Q];
    double block_weight[MAX_Q];
    double block_sum[MAX_Q];
    int num_active = 0;
    int num_blocks = 0;
    double constant_term = 0.0;

    for (int k = 0; k < K; ++k) {
        fitted[k] = 0.0;

        const double a = survival_time_weight(alpha, k);

        if (!(a > 0.0) || !(a == a && a != INFINITY && a != -INFINITY)) {
            return INFINITY;
        }

        constant_term += a * agg.Q[k];

        if (agg.W[k] <= 0.0) {
            continue;
        }

        active_index[num_active] = k;
        block_start[num_blocks] = num_active;
        block_end[num_blocks] = num_active;
        block_weight[num_blocks] = a * agg.W[k];
        block_sum[num_blocks] = a * agg.R[k];

        ++num_active;
        ++num_blocks;

        while (num_blocks >= 2) {
            const int left = num_blocks - 2;
            const int right = num_blocks - 1;
            const double left_mean =
                block_sum[left] / block_weight[left];
            const double right_mean =
                block_sum[right] / block_weight[right];

            if (left_mean + 1e-15 >= right_mean) {
                break;
            }

            block_end[left] = block_end[right];
            block_weight[left] += block_weight[right];
            block_sum[left] += block_sum[right];
            --num_blocks;
        }
    }

    if (num_active == 0) {
        return constant_term;
    }

    double explained = 0.0;

    for (int b = 0; b < num_blocks; ++b) {
        const double mean = block_sum[b] / block_weight[b];
        explained += block_sum[b] * block_sum[b] / block_weight[b];

        for (int j = block_start[b]; j <= block_end[b]; ++j) {
            fitted[active_index[j]] = mean;
        }
    }

    int first_active = active_index[0];
    double carry = fitted[first_active];

    for (int k = 0; k < first_active; ++k) {
        fitted[k] = carry;
    }

    for (int k = first_active + 1; k < K; ++k) {
        if (agg.W[k] > 0.0) {
            carry = fitted[k];
        } else {
            fitted[k] = carry;
        }
    }

    double loss = constant_term - explained;

    if (loss < 0.0 && loss > -1e-9 * (1.0 + constant_term)) {
        loss = 0.0;
    }

    return loss;
}

__host__ __device__
inline double survival_monotone_leaf_loss_pava(
    const SurvivalCurveAgg& agg,
    int K,
    const double* alpha) {

    double fitted[MAX_Q];
    return survival_monotone_leaf_curve_pava(
        agg,
        K,
        alpha,
        fitted);
}

__host__ __device__
inline double survival_unconstrained_leaf_loss_range(
    const SurvivalCurveAgg& agg,
    int K,
    const double* alpha,
    int begin,
    int end) {

    if (K <= 0 || K > MAX_Q ||
        begin < 0 || end > K || begin >= end) {
        return INFINITY;
    }

    double loss = 0.0;

    for (int k = begin; k < end; ++k) {
        const double a = survival_time_weight(alpha, k);

        if (!(a > 0.0) || !(a == a && a != INFINITY && a != -INFINITY)) {
            return INFINITY;
        }

        if (agg.W[k] > 0.0) {
            loss += a *
                (agg.Q[k] - agg.R[k] * agg.R[k] / agg.W[k]);
        }
    }

    if (loss < 0.0 && loss > -1e-9) {
        loss = 0.0;
    }

    return loss;
}

__host__ __device__
inline double survival_monotone_leaf_loss_pava_range(
    const SurvivalCurveAgg& agg,
    int K,
    const double* alpha,
    int begin,
    int end) {

    if (K <= 0 || K > MAX_Q ||
        begin < 0 || end > K || begin >= end) {
        return INFINITY;
    }

    double block_weight[MAX_Q];
    double block_sum[MAX_Q];
    int num_blocks = 0;
    double constant_term = 0.0;

    for (int k = begin; k < end; ++k) {
        const double a = survival_time_weight(alpha, k);

        if (!(a > 0.0) || !(a == a && a != INFINITY && a != -INFINITY)) {
            return INFINITY;
        }

        constant_term += a * agg.Q[k];

        if (agg.W[k] <= 0.0) {
            continue;
        }

        block_weight[num_blocks] = a * agg.W[k];
        block_sum[num_blocks] = a * agg.R[k];
        ++num_blocks;

        while (num_blocks >= 2) {
            const int left = num_blocks - 2;
            const int right = num_blocks - 1;
            const double left_mean =
                block_sum[left] / block_weight[left];
            const double right_mean =
                block_sum[right] / block_weight[right];

            if (left_mean + 1e-15 >= right_mean) {
                break;
            }

            block_weight[left] += block_weight[right];
            block_sum[left] += block_sum[right];
            --num_blocks;
        }
    }

    double explained = 0.0;

    for (int b = 0; b < num_blocks; ++b) {
        explained +=
            block_sum[b] * block_sum[b] / block_weight[b];
    }

    double loss = constant_term - explained;

    if (loss < 0.0 && loss > -1e-9 * (1.0 + constant_term)) {
        loss = 0.0;
    }

    return loss;
}

__host__ __device__
inline bool survival_curve_is_nonincreasing(
    const double* fitted,
    int K,
    double tolerance = 1e-12) {

    if (fitted == nullptr || K <= 0 || K > MAX_Q) {
        return false;
    }

    for (int k = 0; k + 1 < K; ++k) {
        if (fitted[k] + tolerance < fitted[k + 1]) {
            return false;
        }
    }

    return true;
}

__host__ __device__
inline double infeasible_loss() {
    return INFINITY;
}

__host__ __device__
inline double abs_double(double x) {
    return x < 0.0 ? -x : x;
}

__host__ __device__
inline bool finite_double(double x) {
    return x == x && x != INFINITY && x != -INFINITY;
}

__host__ __device__
inline bool valid_q(int q) {
    return q > 0 && q <= MAX_Q;
}

__host__ __device__
inline bool near_zero(double x) {
    return abs_double(x) <= 1e-12;
}

__host__ __device__
inline double loss_negative_tolerance(double Q, double centered) {
    const double scale =
        abs_double(Q) +
        abs_double(centered) +
        1.0;

    return 1e-9 * scale;
}

__host__ __device__
inline LeafAgg zero_leaf_agg() {
    LeafAgg a;
    a.count = 0;
    a.m = 0.0;
    a.Q = 0.0;

    #pragma unroll
    for (int k = 0; k < MAX_Q; ++k) {
        a.s[k] = 0.0;
    }

    return a;
}

__host__ __device__
inline void clear_leaf_agg(LeafAgg* a) {
    a->count = 0;
    a->m = 0.0;
    a->Q = 0.0;

    #pragma unroll
    for (int k = 0; k < MAX_Q; ++k) {
        a->s[k] = 0.0;
    }
}

__host__ __device__
inline bool leaf_agg_has_positive_mass(const LeafAgg& a) {
    return a.count > 0 && a.m > 0.0;
}

__host__ __device__
inline bool leaf_agg_is_finite(const LeafAgg& a, int q) {
    if (!valid_q(q)) {
        return false;
    }

    if (!finite_double(a.m) || !finite_double(a.Q)) {
        return false;
    }

    #pragma unroll
    for (int k = 0; k < MAX_Q; ++k) {
        if (k < q && !finite_double(a.s[k])) {
            return false;
        }
    }

    return true;
}

__host__ __device__
inline bool feasible_leaf_agg(
    const LeafAgg& a,
    int min_samples_leaf,
    double min_weight_leaf = 0.0) {

    return a.count >= min_samples_leaf &&
           a.m > 0.0 &&
           a.m >= min_weight_leaf;
}

__host__ __device__
inline void sanitize_leaf_agg_roundoff(LeafAgg* a, int q) {
    if (a->count == 0) {
        clear_leaf_agg(a);
        return;
    }

    if (a->m < 0.0 && near_zero(a->m)) {
        a->m = 0.0;
    }

    if (a->Q < 0.0 && near_zero(a->Q)) {
        a->Q = 0.0;
    }

    #pragma unroll
    for (int k = 0; k < MAX_Q; ++k) {
        if (k >= q) {
            a->s[k] = 0.0;
        }
    }
}

__host__ __device__
inline LeafAgg add_leaf_aggs(
    const LeafAgg& a,
    const LeafAgg& b,
    int q) {

    LeafAgg out;
    out.count = a.count + b.count;
    out.m = a.m + b.m;
    out.Q = a.Q + b.Q;

    #pragma unroll
    for (int k = 0; k < MAX_Q; ++k) {
        out.s[k] = (k < q) ? (a.s[k] + b.s[k]) : 0.0;
    }

    return out;
}

__host__ __device__
inline void add_leaf_agg_inplace(
    LeafAgg* dst,
    const LeafAgg& src,
    int q) {

    dst->count += src.count;
    dst->m += src.m;
    dst->Q += src.Q;

    #pragma unroll
    for (int k = 0; k < MAX_Q; ++k) {
        if (k < q) {
            dst->s[k] += src.s[k];
        }
    }
}

__host__ __device__
inline LeafAgg sub_leaf_aggs(
    const LeafAgg& a,
    const LeafAgg& b,
    int q) {

    LeafAgg out;
    out.count = a.count - b.count;
    out.m = a.m - b.m;
    out.Q = a.Q - b.Q;

    #pragma unroll
    for (int k = 0; k < MAX_Q; ++k) {
        out.s[k] = (k < q) ? (a.s[k] - b.s[k]) : 0.0;
    }

    if (out.count == 0) {
        clear_leaf_agg(&out);
    } else {
        sanitize_leaf_agg_roundoff(&out, q);
    }

    return out;
}

__host__ __device__
inline void sub_leaf_agg_inplace(
    LeafAgg* dst,
    const LeafAgg& src,
    int q) {

    dst->count -= src.count;
    dst->m -= src.m;
    dst->Q -= src.Q;

    #pragma unroll
    for (int k = 0; k < MAX_Q; ++k) {
        if (k < q) {
            dst->s[k] -= src.s[k];
        }
    }

    if (dst->count == 0) {
        clear_leaf_agg(dst);
    } else {
        sanitize_leaf_agg_roundoff(dst, q);
    }
}

__host__ __device__
inline LeafAgg scale_leaf_agg(
    const LeafAgg& a,
    double alpha,
    int q) {

    LeafAgg out;
    out.count = a.count;
    out.m = alpha * a.m;
    out.Q = alpha * a.Q;

    #pragma unroll
    for (int k = 0; k < MAX_Q; ++k) {
        out.s[k] = (k < q) ? alpha * a.s[k] : 0.0;
    }

    return out;
}

__host__ __device__
inline void add_observation_to_leaf_agg(
    LeafAgg* a,
    int obs,
    int q,
    const double* __restrict__ w,
    const double* __restrict__ wr,
    const double* __restrict__ wnorm2) {

    a->count += 1;
    a->m += w[obs];
    a->Q += wnorm2[obs];

    #pragma unroll
    for (int k = 0; k < MAX_Q; ++k) {
        if (k < q) {
            a->s[k] += wr[obs * q + k];
        }
    }
}

__host__ __device__
inline LeafAgg make_single_observation_leaf_agg(
    int obs,
    int q,
    const double* __restrict__ w,
    const double* __restrict__ wr,
    const double* __restrict__ wnorm2) {

    LeafAgg a = zero_leaf_agg();

    add_observation_to_leaf_agg(
        &a,
        obs,
        q,
        w,
        wr,
        wnorm2);

    return a;
}

__host__ __device__
inline void add_observation_to_leaf_agg_if(
    LeafAgg* a,
    bool predicate,
    int obs,
    int q,
    const double* __restrict__ w,
    const double* __restrict__ wr,
    const double* __restrict__ wnorm2) {

    if (predicate) {
        add_observation_to_leaf_agg(
            a,
            obs,
            q,
            w,
            wr,
            wnorm2);
    }
}

__host__ __device__
inline double squared_norm_s(const LeafAgg& a, int q) {
    double ss = 0.0;

    #pragma unroll
    for (int k = 0; k < MAX_Q; ++k) {
        if (k < q) {
            ss += a.s[k] * a.s[k];
        }
    }

    return ss;
}

__host__ __device__
inline double leaf_loss_from_agg(
    const LeafAgg& a,
    int q) {

    if (!valid_q(q)) {
        return infeasible_loss();
    }

    if (!leaf_agg_has_positive_mass(a)) {
        return infeasible_loss();
    }

    if (!leaf_agg_is_finite(a, q)) {
        return infeasible_loss();
    }

    const double ss = squared_norm_s(a, q);

    if (!finite_double(ss)) {
        return infeasible_loss();
    }

    const double centered = ss / a.m;

    if (!finite_double(centered)) {
        return infeasible_loss();
    }

    const double val = a.Q - centered;

    if (!finite_double(val)) {
        return infeasible_loss();
    }

    if (val < 0.0) {
        const double tol =
            loss_negative_tolerance(
                a.Q,
                centered);

        if (val >= -tol) {
            return 0.0;
        }

        return infeasible_loss();
    }

    return val;
}

__host__ __device__
inline double leaf_objective_from_agg(
    const LeafAgg& a,
    int q) {

    return leaf_loss_from_agg(a, q);
}

__host__ __device__
inline double two_leaf_split_loss(
    const LeafAgg& left,
    const LeafAgg& right,
    int q,
    int min_samples_leaf,
    double min_weight_leaf = 0.0) {

    if (!feasible_leaf_agg(left, min_samples_leaf, min_weight_leaf) ||
        !feasible_leaf_agg(right, min_samples_leaf, min_weight_leaf)) {
        return infeasible_loss();
    }

    const double lval = leaf_loss_from_agg(left, q);
    const double rval = leaf_loss_from_agg(right, q);

    if (!finite_double(lval) || !finite_double(rval)) {
        return infeasible_loss();
    }

    return lval + rval;
}

__host__ __device__
inline double two_leaf_split_objective(
    const LeafAgg& left,
    const LeafAgg& right,
    int q,
    int min_samples_leaf,
    double lambda_eff,
    double min_weight_leaf = 0.0) {

    const double loss =
        two_leaf_split_loss(
            left,
            right,
            q,
            min_samples_leaf,
            min_weight_leaf);

    if (!finite_double(loss)) {
        return infeasible_loss();
    }

    return loss + lambda_eff;
}

__host__ __device__
inline double optional_split_objective(
    const LeafAgg& parent,
    const LeafAgg& left,
    int q,
    int min_samples_leaf,
    double lambda_eff,
    double min_weight_leaf = 0.0) {

    const LeafAgg right =
        sub_leaf_aggs(
            parent,
            left,
            q);

    return two_leaf_split_objective(
        left,
        right,
        q,
        min_samples_leaf,
        lambda_eff,
        min_weight_leaf);
}

__host__ __device__
inline std::size_t prefix_s_index(
    int idx,
    int q,
    int k) {

    return static_cast<std::size_t>(idx) *
               static_cast<std::size_t>(q) +
           static_cast<std::size_t>(k);
}

__host__ __device__
inline void write_leaf_agg_to_prefix_arrays(
    const LeafAgg& a,
    int idx,
    int q,
    int* __restrict__ pfx_count,
    double* __restrict__ pfx_m,
    double* __restrict__ pfx_Q,
    double* __restrict__ pfx_s) {

    pfx_count[idx] = a.count;
    pfx_m[idx] = a.m;
    pfx_Q[idx] = a.Q;

    #pragma unroll
    for (int k = 0; k < MAX_Q; ++k) {
        if (k < q) {
            pfx_s[prefix_s_index(idx, q, k)] = a.s[k];
        }
    }
}

__host__ __device__
inline LeafAgg read_leaf_agg_from_prefix_arrays(
    int idx,
    int q,
    const int* __restrict__ pfx_count,
    const double* __restrict__ pfx_m,
    const double* __restrict__ pfx_Q,
    const double* __restrict__ pfx_s) {

    LeafAgg a;
    a.count = pfx_count[idx];
    a.m = pfx_m[idx];
    a.Q = pfx_Q[idx];

    #pragma unroll
    for (int k = 0; k < MAX_Q; ++k) {
        a.s[k] =
            (k < q)
                ? pfx_s[prefix_s_index(idx, q, k)]
                : 0.0;
    }

    return a;
}

__host__ __device__
inline LeafAgg make_leaf_agg_from_prefix(
    int idx,
    int q,
    const int* __restrict__ pfx_count,
    const double* __restrict__ pfx_m,
    const double* __restrict__ pfx_Q,
    const double* __restrict__ pfx_s) {

    return read_leaf_agg_from_prefix_arrays(
        idx,
        q,
        pfx_count,
        pfx_m,
        pfx_Q,
        pfx_s);
}

__host__ __device__
inline LeafAgg prefix_range_leaf_agg(
    int lo_idx,
    int hi_idx,
    int q,
    const int* __restrict__ pfx_count,
    const double* __restrict__ pfx_m,
    const double* __restrict__ pfx_Q,
    const double* __restrict__ pfx_s) {

    const LeafAgg lo =
        read_leaf_agg_from_prefix_arrays(
            lo_idx,
            q,
            pfx_count,
            pfx_m,
            pfx_Q,
            pfx_s);

    const LeafAgg hi =
        read_leaf_agg_from_prefix_arrays(
            hi_idx,
            q,
            pfx_count,
            pfx_m,
            pfx_Q,
            pfx_s);

    return sub_leaf_aggs(hi, lo, q);
}

__host__ __device__
inline void copy_leaf_agg(
    const LeafAgg& src,
    int q,
    LeafAgg* dst) {

    dst->count = src.count;
    dst->m = src.m;
    dst->Q = src.Q;

    #pragma unroll
    for (int k = 0; k < MAX_Q; ++k) {
        dst->s[k] = (k < q) ? src.s[k] : 0.0;
    }
}

__host__ __device__
inline void prefix_step_add_observation(
    int prev_idx,
    int out_idx,
    int obs,
    int q,
    const int* __restrict__ pfx_count,
    const double* __restrict__ pfx_m,
    const double* __restrict__ pfx_Q,
    const double* __restrict__ pfx_s,
    int* __restrict__ out_count,
    double* __restrict__ out_m,
    double* __restrict__ out_Q,
    double* __restrict__ out_s,
    const double* __restrict__ w,
    const double* __restrict__ wr,
    const double* __restrict__ wnorm2) {

    LeafAgg a =
        read_leaf_agg_from_prefix_arrays(
            prev_idx,
            q,
            pfx_count,
            pfx_m,
            pfx_Q,
            pfx_s);

    add_observation_to_leaf_agg(
        &a,
        obs,
        q,
        w,
        wr,
        wnorm2);

    write_leaf_agg_to_prefix_arrays(
        a,
        out_idx,
        q,
        out_count,
        out_m,
        out_Q,
        out_s);
}

__host__ __device__
inline void compute_leaf_centroid(
    const LeafAgg& a,
    int q,
    double* centroid) {

    if (!valid_q(q) || !(a.m > 0.0)) {
        for (int k = 0; k < q; ++k) {
            centroid[k] = 0.0;
        }
        return;
    }

    for (int k = 0; k < q; ++k) {
        centroid[k] = a.s[k] / a.m;
    }
}

__host__ __device__
inline double leaf_centroid_coord(
    const LeafAgg& a,
    int k) {

    if (!(a.m > 0.0)) {
        return 0.0;
    }

    return a.s[k] / a.m;
}

inline void compute_weighted_embedding_fields(Dataset* dataset) {
    if (dataset == nullptr) {
        return;
    }

    if (dataset->n <= 0) {
        throw std::invalid_argument(
            "Dataset.n must be positive.");
    }

    if (dataset->q <= 0 || dataset->q > MAX_Q) {
        throw std::invalid_argument(
            "Dataset.q must satisfy 1 <= q <= MAX_Q.");
    }

    if (dataset->r.empty()) {
        throw std::invalid_argument(
            "Dataset.r is required to compute weighted embedding fields.");
    }

    if (static_cast<int>(dataset->r.size()) != dataset->n * dataset->q) {
        throw std::invalid_argument(
            "Dataset.r has inconsistent size.");
    }

    if (dataset->w.empty()) {
        dataset->w.assign(
            static_cast<std::size_t>(dataset->n),
            1.0);
    }

    if (static_cast<int>(dataset->w.size()) != dataset->n) {
        throw std::invalid_argument(
            "Dataset.w has inconsistent size.");
    }

    dataset->wr.assign(
        static_cast<std::size_t>(dataset->n * dataset->q),
        0.0);

    dataset->wnorm2.assign(
        static_cast<std::size_t>(dataset->n),
        0.0);

    for (int i = 0; i < dataset->n; ++i) {
        const std::size_t wi_idx =
            static_cast<std::size_t>(i);

        const double wi =
            dataset->w[wi_idx];

        if (!std::isfinite(wi) || wi < 0.0) {
            throw std::invalid_argument(
                "All weights must be finite and nonnegative; "
                "zero-weight rows should be compacted before threshold grids are built.");
        }

        double norm2 = 0.0;

        for (int k = 0; k < dataset->q; ++k) {
            const std::size_t idx =
                static_cast<std::size_t>(i * dataset->q + k);

            const double rik =
                dataset->r[idx];

            if (!std::isfinite(rik)) {
                throw std::invalid_argument(
                    "All embedding entries must be finite.");
            }

            dataset->wr[idx] = wi * rik;
            norm2 += rik * rik;
        }

        dataset->wnorm2[wi_idx] = wi * norm2;
    }
}

}

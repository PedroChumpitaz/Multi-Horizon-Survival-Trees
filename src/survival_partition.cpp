#include "solver.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace survtree {
namespace {

struct SurvivalDepth3Root {
    int feature = -1;
    int split_pos = -1;
    double threshold = std::numeric_limits<double>::quiet_NaN();
};

double elapsed_ms(
    std::chrono::steady_clock::time_point a,
    std::chrono::steady_clock::time_point b) {

    return std::chrono::duration_cast<
        std::chrono::duration<double, std::milli>>(b - a).count();
}

bool is_multi_survival_objective(ObjectiveMode mode) {
    return mode == ObjectiveMode::SurvivalMultiHorizonUnconstrained ||
           mode == ObjectiveMode::SurvivalMultiHorizonMonotone;
}

Dataset normalize_survival_for_depth3_decomp(const Dataset& input) {
    if (input.n <= 0 || input.p <= 0) {
        throw std::invalid_argument(
            "depth3 survival decomp requires n > 0 and p > 0");
    }

    const int K = input.num_horizons;

    if (K <= 0 ||
        input.q != K ||
        static_cast<int>(input.survival_z.size()) != input.n * K ||
        static_cast<int>(input.survival_w.size()) != input.n * K) {
        throw std::invalid_argument(
            "depth3 survival decomp received invalid multi-horizon data");
    }

    if (!input.time_weights.empty() &&
        static_cast<int>(input.time_weights.size()) != K) {
        throw std::invalid_argument(
            "depth3 survival decomp received wrong number of time weights");
    }

    Dataset out;
    out.p = input.p;
    out.q = K;
    out.num_horizons = K;
    out.time_grid = input.time_grid;
    out.time_weights = input.time_weights;
    out.name = input.name;
    out.legacy_scalar_target = false;

    if (out.time_weights.empty()) {
        out.time_weights.assign(static_cast<std::size_t>(K), 1.0);
    }

    out.x.reserve(input.x.size());
    out.survival_z.reserve(input.survival_z.size());
    out.survival_w.reserve(input.survival_w.size());

    if (!input.y.empty()) {
        out.y.reserve(static_cast<std::size_t>(input.n));
    }

    int kept = 0;

    for (int i = 0; i < input.n; ++i) {
        bool positive = false;

        for (int k = 0; k < K; ++k) {
            const double z =
                input.survival_z[
                    static_cast<std::size_t>(i * K + k)];
            const double w =
                input.survival_w[
                    static_cast<std::size_t>(i * K + k)];

            if (!std::isfinite(z) ||
                !std::isfinite(w) ||
                w < 0.0) {
                throw std::invalid_argument(
                    "depth3 survival decomp requires finite z and "
                    "finite nonnegative IPCW weights");
            }

            if (w > 0.0) {
                positive = true;
            }
        }

        if (!positive) {
            continue;
        }

        for (int j = 0; j < input.p; ++j) {
            const double x =
                input.x[
                    static_cast<std::size_t>(i * input.p + j)];

            if (!std::isfinite(x)) {
                throw std::invalid_argument(
                    "depth3 survival decomp requires finite features");
            }

            out.x.push_back(x);
        }

        for (int k = 0; k < K; ++k) {
            out.survival_z.push_back(
                input.survival_z[
                    static_cast<std::size_t>(i * K + k)]);

            out.survival_w.push_back(
                input.survival_w[
                    static_cast<std::size_t>(i * K + k)]);
        }

        if (!input.y.empty()) {
            out.y.push_back(input.y[static_cast<std::size_t>(i)]);
        }

        ++kept;
    }

    out.n = kept;
    out.original_n =
        input.original_n > 0 ? input.original_n : input.n;
    out.n_positive_weight = kept;
    out.n_zero_weight_dropped =
        out.original_n - out.n_positive_weight;

    if (out.n <= 0) {
        throw std::invalid_argument(
            "depth3 survival decomp has no row with positive "
            "multi-horizon IPCW mass");
    }

    return out;
}

std::vector<SurvivalDepth3Root> build_root_grid(
    const Dataset& dataset,
    int min_samples_leaf) {

    std::vector<SurvivalDepth3Root> roots;

    for (int f = 0; f < dataset.p; ++f) {
        std::vector<std::pair<double, int>> values;
        values.reserve(static_cast<std::size_t>(dataset.n));

        for (int i = 0; i < dataset.n; ++i) {
            const double x =
                dataset.x[
                    static_cast<std::size_t>(i * dataset.p + f)];

            values.emplace_back(x, i);
        }

        std::stable_sort(
            values.begin(),
            values.end(),
            [](const auto& a, const auto& b) {
                if (a.first < b.first) return true;
                if (b.first < a.first) return false;
                return a.second < b.second;
            });

        for (int pos = 0; pos + 1 < dataset.n; ++pos) {
            const double a =
                values[static_cast<std::size_t>(pos)].first;
            const double b =
                values[static_cast<std::size_t>(pos + 1)].first;

            if (!(a < b)) {
                continue;
            }

            const int split_pos = pos + 1;

            if (split_pos < min_samples_leaf ||
                dataset.n - split_pos < min_samples_leaf) {
                continue;
            }

            const double threshold = 0.5 * (a + b);

            roots.push_back(
                SurvivalDepth3Root{
                    f,
                    split_pos,
                    threshold});
        }
    }

    return roots;
}

std::vector<std::vector<double>> build_global_threshold_values(
    const Dataset& dataset,
    int min_samples_leaf) {

    std::vector<std::vector<double>> thresholds(
        static_cast<std::size_t>(dataset.p));

    for (int f = 0; f < dataset.p; ++f) {
        std::vector<std::pair<double, int>> values;
        values.reserve(static_cast<std::size_t>(dataset.n));

        for (int i = 0; i < dataset.n; ++i) {
            values.emplace_back(
                dataset.x[
                    static_cast<std::size_t>(
                        i * dataset.p + f)],
                i);
        }

        std::stable_sort(
            values.begin(),
            values.end(),
            [](const auto& a, const auto& b) {
                if (a.first < b.first) return true;
                if (b.first < a.first) return false;
                return a.second < b.second;
            });

        auto& grid_f =
            thresholds[static_cast<std::size_t>(f)];

        for (int pos = 0; pos + 1 < dataset.n; ++pos) {
            const double a =
                values[static_cast<std::size_t>(pos)].first;

            const double b =
                values[static_cast<std::size_t>(pos + 1)].first;

            if (!(a < b)) {
                continue;
            }

            const int split_pos = pos + 1;

            if (split_pos < min_samples_leaf ||
                dataset.n - split_pos < min_samples_leaf) {
                continue;
            }

            grid_f.push_back(0.5 * (a + b));
        }
    }

    return thresholds;
}

void split_full_rows(
    const Dataset& dataset,
    const std::vector<int>& rows,
    int feature,
    double threshold,
    std::vector<int>* left,
    std::vector<int>* right) {

    if (!left || !right) {
        throw std::invalid_argument(
            "depth3 survival canonicalization received null rows");
    }

    left->clear();
    right->clear();

    for (int row : rows) {
        const double x =
            dataset.x[
                static_cast<std::size_t>(
                    row * dataset.p + feature)];

        if (x <= threshold) {
            left->push_back(row);
        } else {
            right->push_back(row);
        }
    }
}

double canonical_global_threshold(
    const Dataset& dataset,
    const std::vector<std::vector<double>>& global_thresholds,
    const std::vector<int>& node_rows,
    int feature,
    double local_threshold) {

    if (feature < 0 || feature >= dataset.p) {
        throw std::invalid_argument(
            "depth3 survival canonicalization received invalid feature");
    }

    if (!std::isfinite(local_threshold)) {
        throw std::invalid_argument(
            "depth3 survival canonicalization received non-finite threshold");
    }

    const auto& grid_f =
        global_thresholds[static_cast<std::size_t>(feature)];

    if (grid_f.empty()) {
        throw std::runtime_error(
            "No global threshold exists for active depth3 split");
    }

    for (double candidate : grid_f) {
        bool same_partition = true;

        for (int row : node_rows) {
            const double x =
                dataset.x[
                    static_cast<std::size_t>(
                        row * dataset.p + feature)];

            const bool local_left =
                x <= local_threshold;

            const bool global_left =
                x <= candidate;

            if (local_left != global_left) {
                same_partition = false;
                break;
            }
        }

        if (same_partition) {
            return candidate;
        }
    }

    throw std::runtime_error(
        "Could not map a subset-local split onto the global "
        "training empirical threshold grid");
}

void canonicalize_depth2_side_to_global_grid(
    const Dataset& full_dataset,
    const std::vector<std::vector<double>>& global_thresholds,
    const std::vector<int>& side_rows,
    SolveResult* side) {

    if (!side) {
        throw std::invalid_argument(
            "depth3 survival canonicalization received null result");
    }

    TreeConfig& config = side->config;

    if (config.root_feature < 0) {
        return;
    }

    config.root_threshold =
        canonical_global_threshold(
            full_dataset,
            global_thresholds,
            side_rows,
            config.root_feature,
            config.root_threshold);

    std::vector<int> root_left;
    std::vector<int> root_right;

    split_full_rows(
        full_dataset,
        side_rows,
        config.root_feature,
        config.root_threshold,
        &root_left,
        &root_right);

    if (config.left_feature >= 0) {
        config.left_threshold =
            canonical_global_threshold(
                full_dataset,
                global_thresholds,
                root_left,
                config.left_feature,
                config.left_threshold);
    }

    if (config.right_feature >= 0) {
        config.right_threshold =
            canonical_global_threshold(
                full_dataset,
                global_thresholds,
                root_right,
                config.right_feature,
                config.right_threshold);
    }
}

void partition_root(
    const Dataset& dataset,
    const SurvivalDepth3Root& root,
    std::vector<int>* left,
    std::vector<int>* right) {

    if (!left || !right) {
        throw std::invalid_argument(
            "depth3 survival decomp received null row output");
    }

    left->clear();
    right->clear();

    for (int i = 0; i < dataset.n; ++i) {
        const double x =
            dataset.x[
                static_cast<std::size_t>(
                    i * dataset.p + root.feature)];

        if (x <= root.threshold) {
            left->push_back(i);
        } else {
            right->push_back(i);
        }
    }
}

double survival_rows_total_mass(
    const Dataset& dataset,
    const std::vector<int>& rows) {

    double mass = 0.0;
    const int K = dataset.num_horizons;

    for (int row : rows) {
        for (int k = 0; k < K; ++k) {
            mass +=
                dataset.survival_w[
                    static_cast<std::size_t>(row * K + k)];
        }
    }

    return mass;
}

Dataset make_survival_subset(
    const Dataset& dataset,
    const std::vector<int>& rows,
    const std::string& suffix) {

    Dataset out;

    out.n = static_cast<int>(rows.size());
    out.p = dataset.p;
    out.q = dataset.q;
    out.num_horizons = dataset.num_horizons;

    out.time_grid = dataset.time_grid;
    out.time_weights = dataset.time_weights;

    out.name = dataset.name + suffix;
    out.legacy_scalar_target = false;

    out.x.reserve(
        static_cast<std::size_t>(out.n) *
        static_cast<std::size_t>(out.p));

    out.survival_z.reserve(
        static_cast<std::size_t>(out.n) *
        static_cast<std::size_t>(out.num_horizons));

    out.survival_w.reserve(
        static_cast<std::size_t>(out.n) *
        static_cast<std::size_t>(out.num_horizons));

    if (!dataset.y.empty()) {
        out.y.reserve(static_cast<std::size_t>(out.n));
    }

    for (int obs : rows) {
        if (obs < 0 || obs >= dataset.n) {
            throw std::runtime_error(
                "depth3 survival decomp row index out of range");
        }

        for (int j = 0; j < dataset.p; ++j) {
            out.x.push_back(
                dataset.x[
                    static_cast<std::size_t>(
                        obs * dataset.p + j)]);
        }

        for (int k = 0; k < dataset.num_horizons; ++k) {
            const std::size_t idx =
                static_cast<std::size_t>(
                    obs * dataset.num_horizons + k);

            out.survival_z.push_back(dataset.survival_z[idx]);
            out.survival_w.push_back(dataset.survival_w[idx]);
        }

        if (!dataset.y.empty()) {
            out.y.push_back(
                dataset.y[static_cast<std::size_t>(obs)]);
        }
    }

    return out;
}

SolverOptions nested_depth2_options(
    const SolverOptions& parent) {

    SolverOptions out = parent;

    out.depth = 2;
    out.backend = BackendMode::CUDA;
    out.mode = SolveMode::Exact;

    out.verify_cpu_small = false;
    out.print_leaves = false;
    out.verbose = false;

    out.max_root_batch_size = 0;

    out.use_depth3_h2_interval_lb = false;

    return out;
}

SolveResult solve_side_exact(
    const Dataset& side,
    const SolverOptions& parent) {

    SolverOptions options = nested_depth2_options(parent);

    SolveResult result =
        solve_subtree_survival_curve_gpu(
            side,
            std::nullopt,
            options);

    if (!result.global_optimality_certified) {
        throw std::runtime_error(
            "depth3 survival decomp requires certified exact "
            "depth2 CUDA subproblems");
    }

    return result;
}

SolveResult lift_depth2_survival_to_depth3(
    const SolveResult& depth2_result) {

    SolveResult out = depth2_result;
    out.depth = 3;

    for (int& leaf_id : out.leaf_ids) {
        leaf_id *= 2;
    }

    return out;
}

void append_survival_side(
    const SolveResult& side,
    int leaf_offset,
    SolveResult* out) {

    if (!out) {
        throw std::invalid_argument(
            "depth3 survival decomp received null result output");
    }

    const int K = side.num_horizons;

    if (K <= 0 ||
        static_cast<int>(side.leaf_ids.size()) != side.num_leaves ||
        static_cast<int>(side.leaf_counts.size()) != side.num_leaves ||
        static_cast<int>(side.leaf_masses.size()) != side.num_leaves ||
        static_cast<int>(side.leaf_survival_curves.size()) !=
            side.num_leaves * K ||
        static_cast<int>(side.leaf_horizon_weights.size()) !=
            side.num_leaves * K) {
        throw std::runtime_error(
            "depth3 survival decomp received incomplete "
            "depth2 survival leaf summaries");
    }

    for (int id : side.leaf_ids) {
        out->leaf_ids.push_back(leaf_offset + id);
    }

    out->leaf_counts.insert(
        out->leaf_counts.end(),
        side.leaf_counts.begin(),
        side.leaf_counts.end());

    out->leaf_masses.insert(
        out->leaf_masses.end(),
        side.leaf_masses.begin(),
        side.leaf_masses.end());

    out->leaf_centroids.insert(
        out->leaf_centroids.end(),
        side.leaf_centroids.begin(),
        side.leaf_centroids.end());

    out->leaf_survival_curves.insert(
        out->leaf_survival_curves.end(),
        side.leaf_survival_curves.begin(),
        side.leaf_survival_curves.end());

    out->leaf_horizon_weights.insert(
        out->leaf_horizon_weights.end(),
        side.leaf_horizon_weights.begin(),
        side.leaf_horizon_weights.end());
}

SolveResult combine_root(
    const SurvivalDepth3Root& root,
    const SolveResult& left,
    const SolveResult& right,
    const SolverOptions& options) {

    SolveResult out;

    const double lambda_eff =
        effective_lambda_from_options(options);

    out.depth = 3;
    out.q = left.q;
    out.num_horizons = left.num_horizons;
    out.time_grid = left.time_grid;
    out.time_weights = left.time_weights;

    out.lambda_eff = lambda_eff;

    out.weighted_sse =
        left.weighted_sse + right.weighted_sse;

    out.num_splits =
        1 + left.num_splits + right.num_splits;

    out.penalty =
        lambda_eff *
        static_cast<double>(out.num_splits);

    out.objective =
        out.weighted_sse + out.penalty;

    out.error = out.objective;

    out.config.root_feature = root.feature;
    out.config.root_threshold = root.threshold;

    out.config.left_feature =
        left.config.root_feature;
    out.config.left_threshold =
        left.config.root_threshold;

    out.config.ll_feature =
        left.config.left_feature;
    out.config.ll_threshold =
        left.config.left_threshold;

    out.config.lr_feature =
        left.config.right_feature;
    out.config.lr_threshold =
        left.config.right_threshold;

    out.config.right_feature =
        right.config.root_feature;
    out.config.right_threshold =
        right.config.root_threshold;

    out.config.rl_feature =
        right.config.left_feature;
    out.config.rl_threshold =
        right.config.left_threshold;

    out.config.rr_feature =
        right.config.right_feature;
    out.config.rr_threshold =
        right.config.right_threshold;

    append_survival_side(left, 0, &out);
    append_survival_side(right, 4, &out);

    out.num_leaves =
        static_cast<int>(out.leaf_ids.size());

    out.survival_mode = true;
    out.backend = "cuda";
    out.mode = "exact";
    out.objective_mode =
        objective_mode_to_string(options.objective_mode);

    out.core_objective =
        options.objective_mode ==
                ObjectiveMode::SurvivalMultiHorizonMonotone
            ? "multi_horizon_ipcw_brier_monotone_pava"
            : "multi_horizon_ipcw_brier_unconstrained";

    out.global_optimality_certified =
        left.global_optimality_certified &&
        right.global_optimality_certified &&
        options.mode == SolveMode::Exact;

    return out;
}

void copy_top_level_metadata(
    const SolveResult& baseline,
    const SolverOptions& options,
    SolveResult* result) {

    if (!result) return;

    result->depth = 3;
    result->q = baseline.q;

    result->original_n = baseline.original_n;
    result->n_positive_weight = baseline.n_positive_weight;
    result->n_zero_weight_dropped = baseline.n_zero_weight_dropped;
    result->weight_sum = baseline.weight_sum;
    result->weight_max = baseline.weight_max;

    result->survival_mode = true;
    result->tau = baseline.tau;
    result->num_horizons = baseline.num_horizons;
    result->time_grid = baseline.time_grid;
    result->time_weights = baseline.time_weights;

    result->lambda_eff =
        effective_lambda_from_options(options);
    result->backend = "cuda";
    result->mode = "exact";

    result->lower_bound = result->objective;
    result->upper_bound = result->objective;
    result->optimality_gap = 0.0;
}

}

SolveResult solve_nested_survival_curve_gpu_decomp(
    const Dataset& dataset_input,
    const std::optional<WarmStartTree>& warm_start,
    const SolverOptions& options_input) {

    SolverOptions options = options_input;
    options.backend = BackendMode::CUDA;
    options.depth = 3;
    options.survival_mode = true;

    if (!is_multi_survival_objective(options.objective_mode)) {
        throw std::invalid_argument(
            "depth3 survival decomp requires a multi-horizon "
            "survival objective");
    }

    if (options.mode != SolveMode::Exact) {
        throw std::invalid_argument(
            "depth3 survival decomp supports exact mode only");
    }

    if (warm_start.has_value()) {
        throw std::invalid_argument(
            "depth3 survival decomp v0 does not use warm starts");
    }

    if (options.use_eig_pruning_lb) {
        throw std::invalid_argument(
            "depth3 survival decomp does not support eig pruning");
    }

    if (options.min_samples_leaf < 1) {
        throw std::invalid_argument(
            "min_samples_leaf must be >= 1");
    }

    if (!std::isfinite(options.lambda) ||
        options.lambda < 0.0) {
        throw std::invalid_argument(
            "lambda must be finite and nonnegative");
    }

    const auto total_t0 =
        std::chrono::steady_clock::now();

    Dataset dataset =
        normalize_survival_for_depth3_decomp(
            dataset_input);

    SolverOptions baseline_options =
        nested_depth2_options(options);

    const auto baseline_t0 =
        std::chrono::steady_clock::now();

    SolveResult baseline =
        solve_subtree_survival_curve_gpu(
            dataset,
            std::nullopt,
            baseline_options);

    const double baseline_ms =
        elapsed_ms(
            baseline_t0,
            std::chrono::steady_clock::now());

    if (!baseline.global_optimality_certified) {
        throw std::runtime_error(
            "depth3 survival decomp baseline depth2 solve "
            "was not certified");
    }

    SolveResult best =
        lift_depth2_survival_to_depth3(baseline);

    std::size_t peak_gpu_memory_bytes =
        baseline.gpu_memory_bytes;

    double nested_gpu_ms =
        baseline.runtime_ms;

    const auto grid_t0 =
        std::chrono::steady_clock::now();

    const std::vector<SurvivalDepth3Root> roots =
        build_root_grid(
            dataset,
            options.min_samples_leaf);

    const std::vector<std::vector<double>> global_thresholds =
        build_global_threshold_values(
            dataset,
            options.min_samples_leaf);

    const double grid_ms =
        elapsed_ms(
            grid_t0,
            std::chrono::steady_clock::now());

    if (options.verbose) {
        std::cerr
            << "[depth3-survival-decomp] start"
            << " n=" << dataset.n
            << " p=" << dataset.p
            << " K=" << dataset.num_horizons
            << " roots=" << roots.size()
            << " baseline_obj=" << baseline.objective
            << " baseline_ms=" << baseline_ms
            << " grid_ms=" << grid_ms
            << std::endl;
    }

    int valid_roots = 0;
    int evaluated_roots = 0;
    int evaluated_subtrees = 0;

    std::vector<int> left_rows;
    std::vector<int> right_rows;

    for (std::size_t root_index = 0;
         root_index < roots.size();
         ++root_index) {

        const SurvivalDepth3Root& root =
            roots[root_index];

        partition_root(
            dataset,
            root,
            &left_rows,
            &right_rows);

        if (static_cast<int>(left_rows.size()) <
                options.min_samples_leaf ||
            static_cast<int>(right_rows.size()) <
                options.min_samples_leaf) {
            continue;
        }

        if (options.min_weight_leaf > 0.0) {
            const double left_mass =
                survival_rows_total_mass(
                    dataset,
                    left_rows);

            const double right_mass =
                survival_rows_total_mass(
                    dataset,
                    right_rows);

            if (left_mass < options.min_weight_leaf ||
                right_mass < options.min_weight_leaf) {
                continue;
            }
        }

        ++valid_roots;

        Dataset left_dataset =
            make_survival_subset(
                dataset,
                left_rows,
                ":depth3_left");

        Dataset right_dataset =
            make_survival_subset(
                dataset,
                right_rows,
                ":depth3_right");

        if (options.verbose) {
            std::cerr
                << "[depth3-survival-decomp] root_begin"
                << " idx=" << root_index
                << " feature=" << root.feature
                << " threshold=" << root.threshold
                << " left_n=" << left_dataset.n
                << " right_n=" << right_dataset.n
                << " incumbent=" << best.objective
                << std::endl;
        }

        SolveResult left =
            solve_side_exact(
                left_dataset,
                options);

        SolveResult right =
            solve_side_exact(
                right_dataset,
                options);

        canonicalize_depth2_side_to_global_grid(
            dataset,
            global_thresholds,
            left_rows,
            &left);

        canonicalize_depth2_side_to_global_grid(
            dataset,
            global_thresholds,
            right_rows,
            &right);

        nested_gpu_ms +=
            left.runtime_ms + right.runtime_ms;

        peak_gpu_memory_bytes =
            std::max(
                peak_gpu_memory_bytes,
                std::max(
                    left.gpu_memory_bytes,
                    right.gpu_memory_bytes));

        SolveResult candidate =
            combine_root(
                root,
                left,
                right,
                options);

        ++evaluated_roots;
        evaluated_subtrees += 2;

        if (candidate.objective < best.objective) {
            best = std::move(candidate);
        }

        if (options.verbose) {
            std::cerr
                << "[depth3-survival-decomp] root_done"
                << " idx=" << root_index
                << " incumbent=" << best.objective
                << std::endl;
        }
    }

    best.global_optimality_certified = true;

    best.num_candidate_roots =
        static_cast<int>(roots.size());
    best.num_valid_roots = valid_roots;
    best.num_fully_evaluated_roots =
        evaluated_roots;

    best.num_evaluated_roots =
        evaluated_roots;
    best.num_evaluated_subtrees =
        evaluated_subtrees;

    best.num_pruned_nodes = 0;
    best.num_pruned_intervals = 0;

    best.preprocessing_ms = grid_ms;
    best.gpu_solve_ms = nested_gpu_ms;
    best.gpu_memory_bytes =
        peak_gpu_memory_bytes;

    best.runtime_ms =
        elapsed_ms(
            total_t0,
            std::chrono::steady_clock::now());

    copy_top_level_metadata(
        baseline,
        options,
        &best);

    if (options.verbose) {
        std::cerr
            << "[depth3-survival-decomp] done"
            << " objective=" << best.objective
            << " candidate_roots=" << roots.size()
            << " valid_roots=" << valid_roots
            << " evaluated_roots=" << evaluated_roots
            << " runtime_ms=" << best.runtime_ms
            << " peak_gpu_memory_bytes="
            << best.gpu_memory_bytes
            << std::endl;
    }

    return best;
}

}

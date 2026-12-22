#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace survtree {

static constexpr int MAX_Q = 32;

static constexpr int MAX_DEPTH2_LEAVES = 4;
static constexpr int MAX_DEPTH3_LEAVES = 8;
static constexpr int MAX_DEPTH4_LEAVES = 16;
static constexpr int MAX_DEPTH5_LEAVES = 32;
static constexpr int MAX_DEPTH6_LEAVES = 64;

static constexpr int MAX_TREE_LEAVES = MAX_DEPTH6_LEAVES;

static constexpr int MAX_DEPTH2_SPLITS = 3;
static constexpr int MAX_DEPTH3_SPLITS = 7;
static constexpr int MAX_DEPTH4_SPLITS = 15;
static constexpr int MAX_DEPTH5_SPLITS = 31;
static constexpr int MAX_DEPTH6_SPLITS = 63;

static constexpr int MAX_TREE_SPLITS = MAX_DEPTH6_SPLITS;

enum class SolveMode {
    Exact,
    Heuristic
};

enum class ObjectiveMode {
    Regression,

    SpectralSSE,

    NCutVariableLeaf,

    SurvivalMultiHorizonUnconstrained,

    SurvivalMultiHorizonMonotone
};

enum class BackendMode {
    CUDA,
    CPUReference
};

enum class TimeBlockBoundMode {
    None,
    DiagnosticPenalized,
    Penalized
};

struct SolverOptions {
    int depth = 3;

    double lambda = 0.0;

    int min_samples_leaf = 1;

    double min_weight_leaf = 0.0;

    bool survival_mode = false;

    double tau = std::numeric_limits<double>::quiet_NaN();

    std::vector<double> time_grid;
    std::vector<double> time_weights;

    TimeBlockBoundMode time_block_bound_mode = TimeBlockBoundMode::None;
    double bound_tolerance = 1e-9;

    int bound_threads = 0;

    SolveMode mode = SolveMode::Exact;
    ObjectiveMode objective_mode = ObjectiveMode::SpectralSSE;
    BackendMode backend = BackendMode::CUDA;

    bool ncut_corrected = false;

    bool use_eig_pruning_lb = false;

    bool use_depth3_h2_interval_lb = false;

    bool verify_cpu_small = false;
    bool print_leaves = false;
    bool verbose = false;

    int max_root_batch_size = 0;
    int cuda_block_size = 0;
};

struct TreeConfig {

    int root_feature = -1;
    double root_threshold = std::numeric_limits<double>::quiet_NaN();

    int left_feature = -1;
    double left_threshold = std::numeric_limits<double>::quiet_NaN();

    int right_feature = -1;
    double right_threshold = std::numeric_limits<double>::quiet_NaN();

    int ll_feature = -1;
    double ll_threshold = std::numeric_limits<double>::quiet_NaN();

    int lr_feature = -1;
    double lr_threshold = std::numeric_limits<double>::quiet_NaN();

    int rl_feature = -1;
    double rl_threshold = std::numeric_limits<double>::quiet_NaN();

    int rr_feature = -1;
    double rr_threshold = std::numeric_limits<double>::quiet_NaN();

    double pred_LL = std::numeric_limits<double>::quiet_NaN();
    double pred_LR = std::numeric_limits<double>::quiet_NaN();
    double pred_RL = std::numeric_limits<double>::quiet_NaN();
    double pred_RR = std::numeric_limits<double>::quiet_NaN();

    std::vector<int> heap_feature;
    std::vector<double> heap_threshold;
};

struct SolveResult {
    double error = 0.0;

    double objective = 0.0;
    double weighted_sse = 0.0;
    double penalty = 0.0;

    double lambda_eff = 0.0;

    int original_n = 0;
    int n_positive_weight = 0;
    int n_zero_weight_dropped = 0;
    double weight_sum = 0.0;
    double weight_max = 0.0;

    bool survival_mode = false;
    double tau = std::numeric_limits<double>::quiet_NaN();
    int num_horizons = 0;
    std::vector<double> time_grid;
    std::vector<double> time_weights;

    int depth = 0;
    int q = 1;

    int num_splits = 0;
    int num_leaves = 0;

    bool global_optimality_certified = false;
    int num_pruned_intervals = 0;
    int num_h2_bound_calls = 0;
    int num_h2_bound_pruned_roots = 0;
    int num_h2_bound_invalid = 0;
    int num_h2_bound_pruned_intervals = 0;

    double h2_bound_ms = 0.0;
    double h2_bound_min = std::numeric_limits<double>::infinity();
    double h2_bound_max = -std::numeric_limits<double>::infinity();

    std::string mode = "exact";

    std::string objective_mode = "spectral_sse";

    std::string core_objective = "weighted_sse";

    std::string backend = "cuda";

    TreeConfig config;

    std::vector<double> leaf_centroids;
    std::vector<double> leaf_masses;
    std::vector<int> leaf_counts;

    std::vector<int> leaf_ids;

    std::vector<double> leaf_survival_curves;
    std::vector<double> leaf_horizon_weights;

    double lower_bound = 0.0;
    double upper_bound = 0.0;
    double optimality_gap = 0.0;
    int num_bound_calls = 0;
    double bound_time_ms = 0.0;
    int bound_threads_used = 0;

    std::string time_block_bound_mode = "none";
    std::string time_block_partition = "singleton";
    int num_candidate_roots = 0;
    int num_valid_roots = 0;
    int num_fully_evaluated_roots = 0;
    int num_block_bound_pruned_roots = 0;
    std::int64_t num_block_subproblems = 0;
    double initial_upper_bound =
        std::numeric_limits<double>::infinity();
    double minimum_root_bound =
        std::numeric_limits<double>::infinity();
    double maximum_root_bound =
        -std::numeric_limits<double>::infinity();
    double maximum_bound_validity_violation = 0.0;

    bool warm_start_provided = false;
    bool warm_start_feasible = false;
    bool warm_start_used_as_candidate = false;
    bool warm_start_improved_solution = false;
    double warm_start_objective = std::numeric_limits<double>::infinity();

    bool cpu_verification_run = false;
    bool cpu_verification_passed = false;
    double cpu_objective = std::numeric_limits<double>::infinity();
    double cpu_weighted_sse = std::numeric_limits<double>::infinity();
    double verification_abs_diff_objective =
        std::numeric_limits<double>::infinity();
    double verification_abs_diff_weighted_sse =
        std::numeric_limits<double>::infinity();

    int num_pruned_nodes = 0;
    int num_evaluated_roots = 0;
    int num_evaluated_subtrees = 0;

    double runtime_ms = 0.0;
    double preprocessing_ms = 0.0;
    double gpu_solve_ms = 0.0;
    double postprocess_ms = 0.0;

    std::size_t gpu_memory_bytes = 0;
};

struct Dataset {
    int n = 0;
    int p = 0;

    int q = 1;

    std::vector<double> x;

    std::vector<double> y;

    std::vector<double> r;

    std::vector<double> w;

    std::vector<double> wr;

    std::vector<double> wnorm2;

    int num_horizons = 0;
    std::vector<double> survival_z;
    std::vector<double> survival_w;
    std::vector<double> time_weights;
    std::vector<double> time_grid;

    std::string name;

    int original_n = 0;
    int n_positive_weight = 0;
    int n_zero_weight_dropped = 0;
    double weight_sum = 0.0;
    double weight_max = 0.0;

    bool legacy_scalar_target = false;

    Dataset() = default;
};

struct WarmStartTree {
    int root_feature = -1;
    double root_threshold = std::numeric_limits<double>::quiet_NaN();

    int left_feature = -1;
    double left_threshold = std::numeric_limits<double>::quiet_NaN();

    int right_feature = -1;
    double right_threshold = std::numeric_limits<double>::quiet_NaN();

    int ll_feature = -1;
    double ll_threshold = std::numeric_limits<double>::quiet_NaN();

    int lr_feature = -1;
    double lr_threshold = std::numeric_limits<double>::quiet_NaN();

    int rl_feature = -1;
    double rl_threshold = std::numeric_limits<double>::quiet_NaN();

    int rr_feature = -1;
    double rr_threshold = std::numeric_limits<double>::quiet_NaN();

    std::vector<int> heap_feature;
    std::vector<double> heap_threshold;
};

}

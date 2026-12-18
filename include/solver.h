#pragma once

#include <optional>
#include <string>

#include "types.h"

namespace survtree {

SolveResult solve_subtree_weighted_tree_gpu(
    const Dataset& dataset,
    const std::optional<WarmStartTree>& warm_start = std::nullopt,
    const SolverOptions& options = SolverOptions{});

SolveResult solve_subtree_survival_curve_gpu(
    const Dataset& dataset,
    const std::optional<WarmStartTree>& warm_start = std::nullopt,
    const SolverOptions& options = SolverOptions{});

SolveResult solve_nested_survival_curve_gpu_decomp(
    const Dataset& dataset,
    const std::optional<WarmStartTree>& warm_start = std::nullopt,
    const SolverOptions& options = SolverOptions{});

SolveResult solve_nested_weighted_tree_gpu(
    const Dataset& dataset,
    const std::optional<WarmStartTree>& warm_start = std::nullopt,
    const SolverOptions& options = SolverOptions{});

SolveResult solve_depth456_weighted_tree_gpu(
    const Dataset& dataset,
    const std::optional<WarmStartTree>& warm_start = std::nullopt,
    const SolverOptions& options = SolverOptions{});

inline SolveResult solve_subtree_survival_ipcw_gpu(
    const Dataset& dataset,
    const std::optional<WarmStartTree>& warm_start = std::nullopt,
    SolverOptions options = SolverOptions{}) {

    options.depth = 2;
    options.objective_mode = ObjectiveMode::SpectralSSE;
    options.survival_mode = true;
    return solve_subtree_weighted_tree_gpu(dataset, warm_start, options);
}

inline SolveResult solve_nested_survival_ipcw_gpu(
    const Dataset& dataset,
    const std::optional<WarmStartTree>& warm_start = std::nullopt,
    SolverOptions options = SolverOptions{}) {

    options.depth = 3;
    options.objective_mode = ObjectiveMode::SpectralSSE;
    options.survival_mode = true;
    return solve_nested_weighted_tree_gpu(dataset, warm_start, options);
}

SolveResult solve_subtree_weighted_tree_cpu_reference(
    const Dataset& dataset,
    const std::optional<WarmStartTree>& warm_start = std::nullopt,
    const SolverOptions& options = SolverOptions{});

SolveResult solve_subtree_survival_curve_cpu_reference(
    const Dataset& dataset,
    const std::optional<WarmStartTree>& warm_start = std::nullopt,
    const SolverOptions& options = SolverOptions{});

void run_survival_curve_self_tests();

SolveResult solve_nested_weighted_tree_cpu_reference(
    const Dataset& dataset,
    const std::optional<WarmStartTree>& warm_start = std::nullopt,
    const SolverOptions& options = SolverOptions{});

SolveResult solve_depth456_weighted_tree_cpu_reference(
    const Dataset& dataset,
    const std::optional<WarmStartTree>& warm_start = std::nullopt,
    const SolverOptions& options = SolverOptions{});

SolveResult solve_subtree_regression_gpu(
    const Dataset& dataset,
    const std::optional<WarmStartTree>& warm_start = std::nullopt,
    double lambda = 0.0,
    int min_samples_leaf = 1,
    double min_weight_leaf = 0.0);

SolveResult solve_nested_regression_gpu(
    const Dataset& dataset,
    const std::optional<WarmStartTree>& warm_start = std::nullopt,
    double lambda = 0.0,
    int min_samples_leaf = 1,
    double min_weight_leaf = 0.0,
    bool use_amb_freeleaf_lb = false,
    bool use_pretree_freeleaf_lb = false,
    bool use_amb_leaf_mean_lb = false,
    bool diag_amb_leaf_mean = false);

Dataset read_tree_training_csv(
    const std::string& path,
    int target_index = -1);

Dataset make_train_split(
    const Dataset& dataset,
    int seed,
    double train_ratio,
    int max_rows = 0);

void print_result(
    const SolveResult& result,
    const std::string& label);

double effective_lambda_from_options(
    const SolverOptions& options);

const char* objective_mode_to_string(
    ObjectiveMode mode);

const char* backend_mode_to_string(
    BackendMode mode);

const char* solve_mode_to_string(
    SolveMode mode);

bool dataset_has_spectral_target(
    const Dataset& dataset);

bool dataset_has_survival_curve_target(
    const Dataset& dataset);

}

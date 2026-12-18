#include "solver.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstddef>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <unordered_map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

static constexpr int VERIFY_DEPTH2_MAX_N = 200;
static constexpr int VERIFY_DEPTH2_MAX_P = 32;
static constexpr int VERIFY_DEPTH3_MAX_N = 60;
static constexpr int VERIFY_DEPTH3_MAX_P = 16;

static constexpr int VERIFY_DEPTH456_MAX_N = 30;
static constexpr int VERIFY_DEPTH456_MAX_P = 8;

void show_solver_options(const char* exe_name) {
    std::cout
        << "Usage:\n"
        << "  " << exe_name
        << " --csv <path>"
        << " [--depth <2|3|4|5|6>]"
        << " [--target-index <k>]"
        << " [--objective <auto|regression|spectral|survival-brier|survival-multihorizon-unconstrained|survival-multihorizon-monotone|ncut-variable>]"
        << " [--backend <cuda|cpu-reference>]"
        << " [--mode <exact|heuristic>]"
        << " [--lambda <float>]"
        << " [--min-samples-leaf <int>]"
        << " [--min-weight-leaf <float>]"
        << " [--survival]"
        << " [--tau <float>]"
        << " [--time-grid <t0,t1,...>]"
        << " [--time-weights <a0,a1,...>]"
        << " [--time-block-bound <none|diagnostic-penalized|penalized>]"
        << " [--time-blocks <singleton>]"
        << " [--bound-tol <float>]"
        << " [--bound-threads <int>]"
        << " [--max-root-batch-size <int>]"
        << " [--warm-start \"...\"]"
        << " [--ncut-corrected]"
        << " [--verify-cpu-small]"
        << " [--print-leaves]"
        << " [--verbose]"
        << " [--metrics]"
        << " [--metrics-max-n <int>]"
        << " [--write-assignments <path>]"
        << " [--write-predictions <path>]"
        << " [--write-survival-curves <path>]"
        << " [--self-test-survival]\n\n"
        << "CSV schemas:\n"
        << "  Headerless regression:\n"
        << "    x0,x1,...,x{p-1},y\n"
        << "  Headered regression:\n"
        << "    x0,x1,x2,y\n"
        << "    x0,x1,x2,y0,y1,...\n"
        << "  Spectral / weighted regression:\n"
        << "    x0,x1,x2,w,r0,r1,r2,...\n"
        << "  Fixed-horizon survival/IPCW:\n"
        << "    x0,x1,x2,w,z\n"
        << "    where z = z_i(tau) and w = w_i(tau)\n"
        << "  Multi-horizon survival/IPCW:\n"
        << "    x0,x1,...,z0,z1,...,w0,w1,...\n"
        << "    indexed w* columns are optional and default to one\n\n"
        << "Options:\n"
        << "  --depth <2|3|4|5|6>              Default: 2\n"
        << "  --target-index <k>               1-based index over y* columns\n"
        << "  --objective <auto|regression|spectral|survival-brier|survival-multihorizon-unconstrained|survival-multihorizon-monotone|ncut-variable>\n"
        << "                                   Default: auto\n"
        << "  --backend <cuda|cpu-reference>   Default: cuda\n"
        << "  --mode <exact|heuristic>         Default: exact\n"
        << "  --metrics                         Compute post-hoc tree/clustering metrics\n"
        << "  --metrics-max-n <int>              Max n for exact O(n^2) silhouette. Default: 5000\n"
        << "  --write-assignments <path>         Write row,leaf,label assignments CSV\n"
        << "  --write-predictions <path>         Write scalar predictions, or curves in multi-horizon mode\n"
        << "  --write-survival-curves <path>     Write row,leaf,pred_s0,...,pred_sK-1 CSV\n"
        << "  --self-test-survival               Run deterministic PAVA and depth-2 CPU tests\n"
        << "  --lambda <float>                 Nonnegative split penalty\n"
        << "  --min-samples-leaf <int>         Default: 1\n"
        << "  --min-weight-leaf <float>        Minimum effective leaf mass, default: 0\n"
        << "  --survival                       Alias for weighted scalar survival/IPCW mode\n"
        << "  --tau <float>                    Fixed-horizon metadata recorded in output\n"
        << "  --time-grid <t0,t1,...>          Strictly increasing multi-horizon grid\n"
        << "  --time-weights <a0,a1,...>       Positive alpha_k values; default: all ones\n"
        << "  --time-block-bound <mode>        none, diagnostic-penalized, or penalized\n"
        << "  --time-blocks <singleton>        First patch supports singleton blocks only\n"
        << "  --bound-tol <float>              Bound validation tolerance; default: 1e-9\n"
        << "  --bound-threads <int>            Host bound workers; <=0 means auto (cap 16)\n"
        << "  --max-root-batch-size <int>      <=0 means auto\n"
        << "  --warm-start \"...\"              Feature indices are 0-based\n"
        << "                                   2 values: root_feature,root_threshold\n"
        << "                                   6 values: root,left,right split pairs\n"
        << "                                   14 values: adds LL,LR,RL,RR pairs\n"
        << "                                   depth 4/5/6 warm starts are not implemented yet\n"
        << "  --ncut-corrected                 Equivalent to ncut-variable objective\n"
        << "  --verify-cpu-small               CUDA result checked against CPU oracle\n"
        << "  --print-leaves                   Print leaf summaries\n"
        << "  --verbose                        Extra diagnostics\n\n"
        << "Unsupported until real pruning is implemented:\n"
        << "  --eig-pruning-lb\n";
}

std::string lower_copy(std::string s) {
    std::transform(
        s.begin(),
        s.end(),
        s.begin(),
        [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
    return s;
}

void require_arg_value(int i, int argc, const std::string& arg) {
    if (i + 1 >= argc) {
        throw std::invalid_argument(arg + " requires a value");
    }
}

bool read_integer_field(const std::string& s, int* out) {
    if (!out) return false;

    std::size_t pos = 0;

    try {
        const int v = std::stoi(s, &pos);

        if (pos != s.size()) {
            return false;
        }

        *out = v;
        return true;

    } catch (...) {
        return false;
    }
}

bool parse_double_token(
    const std::string& s,
    double* out,
    bool allow_nan) {

    if (!out) return false;

    const std::string ls = lower_copy(s);

    if (allow_nan && ls == "nan") {
        *out = std::numeric_limits<double>::quiet_NaN();
        return true;
    }

    std::size_t pos = 0;

    try {
        const double v = std::stod(s, &pos);

        if (pos != s.size()) {
            return false;
        }

        if (!allow_nan && !std::isfinite(v)) {
            return false;
        }

        *out = v;
        return true;

    } catch (...) {
        return false;
    }
}

std::vector<std::string> split_comma_separated(const std::string& raw) {
    std::vector<std::string> out;
    std::stringstream ss(raw);
    std::string tok;

    while (std::getline(ss, tok, ',')) {
        std::size_t first = 0;

        while (first < tok.size() &&
               std::isspace(static_cast<unsigned char>(tok[first])) != 0) {
            ++first;
        }

        std::size_t last = tok.size();

        while (last > first &&
               std::isspace(static_cast<unsigned char>(tok[last - 1])) != 0) {
            --last;
        }

        out.push_back(tok.substr(first, last - first));
    }

    return out;
}

std::vector<double> parse_double_list(
    const std::string& raw,
    const std::string& option_name) {

    const std::vector<std::string> tokens = split_comma_separated(raw);
    std::vector<double> values;
    values.reserve(tokens.size());

    if (tokens.empty()) {
        throw std::invalid_argument(option_name + " requires a nonempty list");
    }

    for (const std::string& token : tokens) {
        double value = 0.0;

        if (!parse_double_token(token, &value, false)) {
            throw std::invalid_argument(
                option_name + " contains an invalid numeric value: " + token);
        }

        values.push_back(value);
    }

    return values;
}

bool parse_split_pair(
    const std::vector<std::string>& tokens,
    std::size_t feature_pos,
    std::size_t threshold_pos,
    int* feature_out,
    double* threshold_out,
    bool required,
    std::string* err) {

    if (feature_pos >= tokens.size() ||
        threshold_pos >= tokens.size() ||
        !feature_out ||
        !threshold_out) {
        if (err) {
            *err = "internal split parser index error";
        }

        return false;
    }

    int f = -1;
    double t = std::numeric_limits<double>::quiet_NaN();

    if (!read_integer_field(tokens[feature_pos], &f)) {
        if (err) {
            *err = "failed to parse feature index at token " +
                   std::to_string(feature_pos);
        }

        return false;
    }

    const bool allow_nan = !required || f < 0;

    if (!parse_double_token(tokens[threshold_pos], &t, allow_nan)) {
        if (err) {
            *err = "failed to parse threshold at token " +
                   std::to_string(threshold_pos);
        }

        return false;
    }

    if (required && f < 0) {
        if (err) {
            *err = "required split has negative feature index";
        }

        return false;
    }

    if (f >= 0 && !std::isfinite(t)) {
        if (err) {
            *err = "active split requires finite threshold";
        }

        return false;
    }

    if (f < 0) {
        t = std::numeric_limits<double>::quiet_NaN();
    }

    *feature_out = f;
    *threshold_out = t;

    return true;
}

bool decode_initial_tree(
    const std::string& raw,
    survtree::WarmStartTree* out,
    std::string* err) {

    if (!out) {
        if (err) {
            *err = "internal error: null warm-start output";
        }

        return false;
    }

    const std::vector<std::string> tokens = split_comma_separated(raw);

    if (tokens.size() != 2 &&
        tokens.size() != 6 &&
        tokens.size() != 14) {
        if (err) {
            *err = "expected 2, 6, or 14 comma-separated values";
        }

        return false;
    }

    survtree::WarmStartTree ws{};

    if (!parse_split_pair(
            tokens,
            0,
            1,
            &ws.root_feature,
            &ws.root_threshold,
            true,
            err)) {
        return false;
    }

    if (tokens.size() >= 6) {
        if (!parse_split_pair(
                tokens,
                2,
                3,
                &ws.left_feature,
                &ws.left_threshold,
                false,
                err)) {
            return false;
        }

        if (!parse_split_pair(
                tokens,
                4,
                5,
                &ws.right_feature,
                &ws.right_threshold,
                false,
                err)) {
            return false;
        }
    }

    if (tokens.size() == 14) {
        if (!parse_split_pair(
                tokens,
                6,
                7,
                &ws.ll_feature,
                &ws.ll_threshold,
                false,
                err)) {
            return false;
        }

        if (!parse_split_pair(
                tokens,
                8,
                9,
                &ws.lr_feature,
                &ws.lr_threshold,
                false,
                err)) {
            return false;
        }

        if (!parse_split_pair(
                tokens,
                10,
                11,
                &ws.rl_feature,
                &ws.rl_threshold,
                false,
                err)) {
            return false;
        }

        if (!parse_split_pair(
                tokens,
                12,
                13,
                &ws.rr_feature,
                &ws.rr_threshold,
                false,
                err)) {
            return false;
        }
    }

    *out = ws;
    return true;
}

survtree::ObjectiveMode parse_objective_mode(
    const std::string& raw,
    bool* auto_objective) {

    if (!auto_objective) {
        throw std::invalid_argument("internal error: null auto_objective");
    }

    const std::string s = lower_copy(raw);

    *auto_objective = false;

    if (s == "auto") {
        *auto_objective = true;
        return survtree::ObjectiveMode::SpectralSSE;
    }

    if (s == "regression" || s == "legacy" || s == "sse") {
        return survtree::ObjectiveMode::Regression;
    }

    if (s == "spectral" ||
        s == "spectral-sse" ||
        s == "spectral_sse" ||
        s == "survival" ||
        s == "survival-brier" ||
        s == "survival_brier" ||
        s == "ipcw-brier" ||
        s == "ipcw_brier") {
        return survtree::ObjectiveMode::SpectralSSE;
    }

    if (s == "survival-multihorizon-unconstrained" ||
        s == "survival_multihorizon_unconstrained" ||
        s == "survival-curve-unconstrained" ||
        s == "survival_curve_unconstrained") {
        return survtree::ObjectiveMode::SurvivalMultiHorizonUnconstrained;
    }

    if (s == "survival-multihorizon-monotone" ||
        s == "survival_multihorizon_monotone" ||
        s == "survival-curve-monotone" ||
        s == "survival_curve_monotone") {
        return survtree::ObjectiveMode::SurvivalMultiHorizonMonotone;
    }

    if (s == "ncut" ||
        s == "ncut-variable" ||
        s == "ncut_variable" ||
        s == "ncut-variable-leaf" ||
        s == "ncut_variable_leaf") {
        return survtree::ObjectiveMode::NCutVariableLeaf;
    }

    throw std::invalid_argument("Unknown objective mode: " + raw);
}

bool is_survival_objective_alias(const std::string& raw) {
    const std::string s = lower_copy(raw);

    return s == "survival" ||
           s == "survival-brier" ||
           s == "survival_brier" ||
           s == "ipcw-brier" ||
           s == "ipcw_brier" ||
           s == "survival-multihorizon-unconstrained" ||
           s == "survival_multihorizon_unconstrained" ||
           s == "survival-curve-unconstrained" ||
           s == "survival_curve_unconstrained" ||
           s == "survival-multihorizon-monotone" ||
           s == "survival_multihorizon_monotone" ||
           s == "survival-curve-monotone" ||
           s == "survival_curve_monotone";
}

bool is_survival_curve_objective(survtree::ObjectiveMode mode) {
    return mode == survtree::ObjectiveMode::SurvivalMultiHorizonUnconstrained ||
           mode == survtree::ObjectiveMode::SurvivalMultiHorizonMonotone;
}

survtree::BackendMode parse_backend_mode(const std::string& raw) {
    const std::string s = lower_copy(raw);

    if (s == "cuda" || s == "gpu") {
        return survtree::BackendMode::CUDA;
    }

    if (s == "cpu" ||
        s == "cpu-reference" ||
        s == "cpu_reference" ||
        s == "reference") {
        return survtree::BackendMode::CPUReference;
    }

    throw std::invalid_argument("Unknown backend mode: " + raw);
}

survtree::SolveMode parse_solve_mode(const std::string& raw) {
    const std::string s = lower_copy(raw);

    if (s == "exact") {
        return survtree::SolveMode::Exact;
    }

    if (s == "heuristic") {
        return survtree::SolveMode::Heuristic;
    }

    throw std::invalid_argument("Unknown solve mode: " + raw);
}

survtree::TimeBlockBoundMode parse_time_block_bound_mode(
    const std::string& raw) {

    const std::string s = lower_copy(raw);

    if (s == "none") {
        return survtree::TimeBlockBoundMode::None;
    }

    if (s == "diagnostic-penalized" ||
        s == "diagnostic_penalized") {
        return survtree::TimeBlockBoundMode::DiagnosticPenalized;
    }

    if (s == "penalized") {
        return survtree::TimeBlockBoundMode::Penalized;
    }

    throw std::invalid_argument(
        "Unknown --time-block-bound mode: " + raw);
}

const char* time_block_bound_mode_name(
    survtree::TimeBlockBoundMode mode) {

    switch (mode) {
        case survtree::TimeBlockBoundMode::None:
            return "none";
        case survtree::TimeBlockBoundMode::DiagnosticPenalized:
            return "diagnostic-penalized";
        case survtree::TimeBlockBoundMode::Penalized:
            return "penalized";
    }

    return "unknown";
}

double relative_abs_tolerance(double a, double b) {
    const double scale = std::max(1.0, std::max(std::fabs(a), std::fabs(b)));
    return 1e-8 * scale;
}

bool close_enough(double a, double b) {
    if (std::isnan(a) || std::isnan(b)) {
        return false;
    }

    if (std::isinf(a) || std::isinf(b)) {
        return a == b;
    }

    return std::fabs(a - b) <= relative_abs_tolerance(a, b);
}

bool verification_size_ok(const survtree::Dataset& dataset, int depth) {
    if (depth == 2) {
        return dataset.n <= VERIFY_DEPTH2_MAX_N &&
               dataset.p <= VERIFY_DEPTH2_MAX_P;
    }

    if (depth == 3) {
        return dataset.n <= VERIFY_DEPTH3_MAX_N &&
               dataset.p <= VERIFY_DEPTH3_MAX_P;
    }

    if (depth >= 4 && depth <= 6) {
        return dataset.n <= VERIFY_DEPTH456_MAX_N &&
               dataset.p <= VERIFY_DEPTH456_MAX_P;
    }

    return false;
}

survtree::Dataset make_regression_dataset(const survtree::Dataset& input) {
    if (input.y.empty()) {
        throw std::invalid_argument(
            "Regression objective requested, but dataset has no y target.");
    }

    survtree::Dataset out = input;

    out.q = 1;
    out.r.assign(input.y.begin(), input.y.end());

    if (input.w.empty()) {
        out.w.assign(static_cast<std::size_t>(input.n), 1.0);
    } else {
        out.w = input.w;
    }

    out.wr.clear();
    out.wnorm2.clear();
    out.legacy_scalar_target = true;

    return out;
}

survtree::SolveResult run_solver(
    const survtree::Dataset& dataset,
    int depth,
    const std::optional<survtree::WarmStartTree>& warm_start,
    const survtree::SolverOptions& options) {

    if (depth < 2 || depth > 3) {
        throw std::invalid_argument(
            "Unsupported depth in this build. Expected depth in {2,3}.");
    }

    if (is_survival_curve_objective(options.objective_mode)) {
        if (depth == 2) {
            if (options.backend == survtree::BackendMode::CPUReference) {
                return survtree::solve_subtree_survival_curve_cpu_reference(
                    dataset,
                    warm_start,
                    options);
            }

            return survtree::solve_subtree_survival_curve_gpu(
                dataset,
                warm_start,
                options);
        }

        if (options.backend != survtree::BackendMode::CUDA) {
            throw std::invalid_argument(
                "Multi-horizon survival at depth 3 requires --backend cuda.");
        }

        return survtree::solve_nested_survival_curve_gpu_decomp(
            dataset,
            warm_start,
            options);
    }

    if (options.objective_mode == survtree::ObjectiveMode::Regression) {
        const survtree::Dataset reg_dataset = make_regression_dataset(dataset);

        if (options.backend == survtree::BackendMode::CPUReference) {
            return depth == 3
                ? survtree::solve_nested_weighted_tree_cpu_reference(
                      reg_dataset,
                      warm_start,
                      options)
                : survtree::solve_subtree_weighted_tree_cpu_reference(
                      reg_dataset,
                      warm_start,
                      options);
        }

        return depth == 3
            ? survtree::solve_nested_regression_gpu(
                  reg_dataset,
                  warm_start,
                  options.lambda,
                  options.min_samples_leaf,
                  options.min_weight_leaf,
                  false,
                  false,
                  false,
                  false)
            : survtree::solve_subtree_regression_gpu(
                  reg_dataset,
                  warm_start,
                  options.lambda,
                  options.min_samples_leaf,
                  options.min_weight_leaf);
    }

    if (options.backend == survtree::BackendMode::CPUReference) {
        return depth == 3
            ? survtree::solve_nested_weighted_tree_cpu_reference(
                  dataset,
                  warm_start,
                  options)
            : survtree::solve_subtree_weighted_tree_cpu_reference(
                  dataset,
                  warm_start,
                  options);
    }

    return depth == 3
        ? survtree::solve_nested_weighted_tree_gpu(dataset, warm_start, options)
        : survtree::solve_subtree_weighted_tree_gpu(dataset, warm_start, options);
}

void verify_against_cpu_oracle(
    const survtree::Dataset& dataset,
    int depth,
    const std::optional<survtree::WarmStartTree>& warm_start,
    const survtree::SolverOptions& cuda_options,
    survtree::SolveResult* cuda_result,
    bool verbose) {

    if (!cuda_result) {
        throw std::invalid_argument("internal error: null CUDA result");
    }

    if (cuda_options.backend != survtree::BackendMode::CUDA) {
        if (verbose) {
            std::cerr
                << "verify_cpu_small: skipped because backend is not CUDA.\n";
        }

        return;
    }

    if (!verification_size_ok(dataset, depth)) {
        std::ostringstream msg;

        msg << "--verify-cpu-small requested, but input is above safety limit "
            << "for depth=" << depth
            << " (n=" << dataset.n
            << ", p=" << dataset.p
            << "). Limits: depth2 n<=" << VERIFY_DEPTH2_MAX_N
            << ", p<=" << VERIFY_DEPTH2_MAX_P
            << "; depth3 n<=" << VERIFY_DEPTH3_MAX_N
            << ", p<=" << VERIFY_DEPTH3_MAX_P
            << "; depth4/5/6 n<=" << VERIFY_DEPTH456_MAX_N
            << ", p<=" << VERIFY_DEPTH456_MAX_P << '.';

        throw std::runtime_error(msg.str());
    }

    survtree::SolverOptions cpu_options = cuda_options;
    cpu_options.backend = survtree::BackendMode::CPUReference;
    cpu_options.verify_cpu_small = false;

    const auto t0 = std::chrono::steady_clock::now();

    const survtree::SolveResult cpu_result =
        run_solver(dataset, depth, warm_start, cpu_options);

    const auto t1 = std::chrono::steady_clock::now();

    const double cpu_ms =
        std::chrono::duration_cast<
            std::chrono::duration<double, std::milli>>(t1 - t0)
            .count();

    const double obj_diff =
        std::fabs(cuda_result->objective - cpu_result.objective);

    const double sse_diff =
        std::fabs(cuda_result->weighted_sse - cpu_result.weighted_sse);

    const bool obj_ok =
        close_enough(cuda_result->objective, cpu_result.objective);

    const bool sse_ok =
        close_enough(cuda_result->weighted_sse, cpu_result.weighted_sse);

    cuda_result->cpu_verification_run = true;
    cuda_result->cpu_verification_passed = obj_ok && sse_ok;
    cuda_result->cpu_objective = cpu_result.objective;
    cuda_result->cpu_weighted_sse = cpu_result.weighted_sse;
    cuda_result->verification_abs_diff_objective = obj_diff;
    cuda_result->verification_abs_diff_weighted_sse = sse_diff;

    if (!obj_ok || !sse_ok) {
        std::ostringstream msg;

        msg << "CPU verification failed: "
            << std::setprecision(17)
            << "cuda_objective=" << cuda_result->objective
            << ", cpu_objective=" << cpu_result.objective
            << ", cuda_weighted_sse=" << cuda_result->weighted_sse
            << ", cpu_weighted_sse=" << cpu_result.weighted_sse
            << ", cuda_num_splits=" << cuda_result->num_splits
            << ", cpu_num_splits=" << cpu_result.num_splits;

        throw std::runtime_error(msg.str());
    }

    std::cerr
        << "verify_cpu_small: PASS"
        << " objective_diff=" << std::setprecision(15) << obj_diff
        << " weighted_sse_diff=" << sse_diff
        << " cpu_ms=" << cpu_ms << '\n';
}

void fill_main_side_result_defaults(
    survtree::SolveResult* result,
    const std::optional<survtree::WarmStartTree>& warm_start,
    int depth,
    const survtree::SolverOptions& options,
    survtree::ObjectiveMode objective_mode,
    survtree::BackendMode backend,
    double elapsed_ms) {

    if (!result) {
        return;
    }

    if (result->runtime_ms <= 0.0) {
        result->runtime_ms = elapsed_ms;
    }

    if (result->lambda_eff == 0.0 &&
        survtree::effective_lambda_from_options(options) != 0.0) {
        result->lambda_eff = survtree::effective_lambda_from_options(options);
    }

    if (result->depth == 0) {
        result->depth = depth;
    }

    if (result->mode.empty()) {
        result->mode = survtree::solve_mode_to_string(options.mode);
    }

    if (is_survival_curve_objective(objective_mode)) {
        result->objective_mode =
            survtree::objective_mode_to_string(objective_mode);
    } else if (options.survival_mode && result->q == 1) {
        result->objective_mode = "survival_ipcw_brier";
    } else if (result->objective_mode.empty()) {
        result->objective_mode =
            survtree::objective_mode_to_string(objective_mode);
    }

    if (result->core_objective.empty()) {
        if (objective_mode ==
            survtree::ObjectiveMode::SurvivalMultiHorizonMonotone) {
            result->core_objective =
                "multi_horizon_ipcw_brier_monotone_pava";
        } else if (objective_mode ==
                   survtree::ObjectiveMode::SurvivalMultiHorizonUnconstrained) {
            result->core_objective =
                "multi_horizon_ipcw_brier_unconstrained";
        } else {
            result->core_objective = result->q == 1
                ? "weighted_scalar_sse"
                : "weighted_multioutput_sse";
        }
    }

    if (result->backend.empty()) {
        result->backend = survtree::backend_mode_to_string(backend);
    }

    result->survival_mode =
        options.survival_mode || is_survival_curve_objective(objective_mode);
    result->tau = options.tau;

    if (result->num_horizons == 0 && !options.time_weights.empty()) {
        result->num_horizons = static_cast<int>(options.time_weights.size());
    }
    if (result->time_grid.empty()) result->time_grid = options.time_grid;
    if (result->time_weights.empty()) result->time_weights = options.time_weights;

    if (warm_start.has_value()) {
        result->warm_start_provided = true;
    }

    if (result->error == 0.0 && result->objective != 0.0) {
        result->error = result->objective;
    }
}

void print_generic_heap_config(const survtree::SolveResult& result) {
    const std::vector<int>& heap_feature = result.config.heap_feature;
    const std::vector<double>& heap_threshold = result.config.heap_threshold;

    if (heap_feature.empty() && heap_threshold.empty()) {
        return;
    }

    std::cout << "  heap_features=";

    for (std::size_t i = 0; i < heap_feature.size(); ++i) {
        if (i != 0) {
            std::cout << ',';
        }

        std::cout << heap_feature[i];
    }

    std::cout << '\n';

    std::cout << "  heap_thresholds=" << std::setprecision(17);

    for (std::size_t i = 0; i < heap_threshold.size(); ++i) {
        if (i != 0) {
            std::cout << ',';
        }

        std::cout << heap_threshold[i];
    }

    std::cout << '\n';
}

void print_main_side_diagnostics(const survtree::SolveResult& result) {
    if (result.warm_start_provided ||
        result.warm_start_feasible ||
        result.warm_start_used_as_candidate ||
        result.warm_start_improved_solution ||
        std::isfinite(result.warm_start_objective)) {

        std::cout << "  warm_start_provided="
                  << (result.warm_start_provided ? "true" : "false") << '\n';

        std::cout << "  warm_start_feasible="
                  << (result.warm_start_feasible ? "true" : "false") << '\n';

        std::cout << "  warm_start_used_as_candidate="
                  << (result.warm_start_used_as_candidate ? "true" : "false")
                  << '\n';

        std::cout << "  warm_start_improved_solution="
                  << (result.warm_start_improved_solution ? "true" : "false")
                  << '\n';

        std::cout << "  warm_start_objective="
                  << result.warm_start_objective << '\n';
    }

    if (result.cpu_verification_run) {
        std::cout << "  cpu_verification_run=true\n";

        std::cout << "  cpu_verification_passed="
                  << (result.cpu_verification_passed ? "true" : "false")
                  << '\n';

        std::cout << "  cpu_objective=" << result.cpu_objective << '\n';

        std::cout << "  cpu_weighted_sse="
                  << result.cpu_weighted_sse << '\n';

        std::cout << "  verification_abs_diff_objective="
                  << result.verification_abs_diff_objective << '\n';

        std::cout << "  verification_abs_diff_weighted_sse="
                  << result.verification_abs_diff_weighted_sse << '\n';
    }

    if (result.time_block_bound_mode != "none" ||
        result.num_bound_calls != 0) {

        std::cout << "  time_block_bound_mode="
                  << result.time_block_bound_mode << '\n';
        std::cout << "  time_block_partition="
                  << result.time_block_partition << '\n';
        std::cout << "  lower_bound=" << result.lower_bound << '\n';
        std::cout << "  upper_bound=" << result.upper_bound << '\n';
        std::cout << "  optimality_gap=" << result.optimality_gap << '\n';
        std::cout << "  num_bound_calls="
                  << result.num_bound_calls << '\n';
        std::cout << "  bound_time_ms="
                  << result.bound_time_ms << '\n';
        std::cout << "  bound_threads_used="
                  << result.bound_threads_used << '\n';
        std::cout << "  num_candidate_roots="
                  << result.num_candidate_roots << '\n';
        std::cout << "  num_valid_roots="
                  << result.num_valid_roots << '\n';
        std::cout << "  num_fully_evaluated_roots="
                  << result.num_fully_evaluated_roots << '\n';
        std::cout << "  num_block_bound_pruned_roots="
                  << result.num_block_bound_pruned_roots << '\n';
        std::cout << "  num_block_subproblems="
                  << result.num_block_subproblems << '\n';
        std::cout << "  initial_upper_bound="
                  << result.initial_upper_bound << '\n';
        std::cout << "  minimum_root_bound="
                  << result.minimum_root_bound << '\n';
        std::cout << "  maximum_root_bound="
                  << result.maximum_root_bound << '\n';
        std::cout << "  maximum_bound_validity_violation="
                  << result.maximum_bound_validity_violation << '\n';
    }

    if (result.num_pruned_nodes != 0 ||
        result.num_evaluated_roots != 0 ||
        result.num_evaluated_subtrees != 0) {

        std::cout << "  num_pruned_nodes="
                  << result.num_pruned_nodes << '\n';

        std::cout << "  num_evaluated_roots="
                  << result.num_evaluated_roots << '\n';

        std::cout << "  num_evaluated_subtrees="
                  << result.num_evaluated_subtrees << '\n';
    }
}

}

struct PosthocMetrics {
    bool computed = false;
    bool has_labels = false;
    bool silhouette_skipped = false;

    int num_nonempty_leaves = 0;
    int max_leaf_depth = 0;

    double min_leaf_fraction = std::numeric_limits<double>::quiet_NaN();
    double max_leaf_fraction = std::numeric_limits<double>::quiet_NaN();
    double mean_leaf_fraction = std::numeric_limits<double>::quiet_NaN();

    double ari = std::numeric_limits<double>::quiet_NaN();
    double silhouette_x = std::numeric_limits<double>::quiet_NaN();

    std::vector<int> leaf_id;
    std::vector<int> leaf_depth;
};

struct LeafAssignment {
    int leaf = 0;
    int depth = 0;
};

bool get_explicit_split(
    const survtree::SolveResult& result,
    int node,
    int* feature,
    double* threshold) {

    if (!feature || !threshold) {
        return false;
    }

    const survtree::TreeConfig& c = result.config;

    switch (node) {
        case 0:
            *feature = c.root_feature;
            *threshold = c.root_threshold;
            break;
        case 1:
            *feature = c.left_feature;
            *threshold = c.left_threshold;
            break;
        case 2:
            *feature = c.right_feature;
            *threshold = c.right_threshold;
            break;
        case 3:
            *feature = c.ll_feature;
            *threshold = c.ll_threshold;
            break;
        case 4:
            *feature = c.lr_feature;
            *threshold = c.lr_threshold;
            break;
        case 5:
            *feature = c.rl_feature;
            *threshold = c.rl_threshold;
            break;
        case 6:
            *feature = c.rr_feature;
            *threshold = c.rr_threshold;
            break;
        default:
            return false;
    }

    return *feature >= 0 && std::isfinite(*threshold);
}

LeafAssignment assign_one_explicit_tree(
    const survtree::Dataset& dataset,
    const survtree::SolveResult& result,
    int row,
    int depth) {

    int node = 0;
    int level = 0;
    int code = 0;

    while (level < depth) {
        int feature = -1;
        double threshold = std::numeric_limits<double>::quiet_NaN();

        if (!get_explicit_split(result, node, &feature, &threshold)) {
            break;
        }

        if (feature < 0 || feature >= dataset.p) {
            break;
        }

        const double x =
            dataset.x[static_cast<std::size_t>(row * dataset.p + feature)];

        const bool go_left = x <= threshold;

        code = 2 * code + (go_left ? 0 : 1);
        node = go_left ? 2 * node + 1 : 2 * node + 2;
        ++level;
    }

    LeafAssignment out;
    out.leaf = code << std::max(0, depth - level);
    out.depth = level;
    return out;
}

LeafAssignment assign_one_heap_tree(
    const survtree::Dataset& dataset,
    const survtree::SolveResult& result,
    int row,
    int depth) {

    const std::vector<int>& heap_feature = result.config.heap_feature;
    const std::vector<double>& heap_threshold = result.config.heap_threshold;

    int node = 0;
    int level = 0;
    int code = 0;

    while (level < depth &&
           node >= 0 &&
           node < static_cast<int>(heap_feature.size()) &&
           node < static_cast<int>(heap_threshold.size())) {

        const int feature = heap_feature[static_cast<std::size_t>(node)];
        const double threshold =
            heap_threshold[static_cast<std::size_t>(node)];

        if (feature < 0 || feature >= dataset.p || !std::isfinite(threshold)) {
            break;
        }

        const double x =
            dataset.x[static_cast<std::size_t>(row * dataset.p + feature)];

        const bool go_left = x <= threshold;

        code = 2 * code + (go_left ? 0 : 1);
        node = go_left ? 2 * node + 1 : 2 * node + 2;
        ++level;
    }

    LeafAssignment out;
    out.leaf = code << std::max(0, depth - level);
    out.depth = level;
    return out;
}

PosthocMetrics assign_all_leaves(
    const survtree::Dataset& dataset,
    const survtree::SolveResult& result,
    int depth) {

    PosthocMetrics m;
    m.leaf_id.assign(static_cast<std::size_t>(dataset.n), 0);
    m.leaf_depth.assign(static_cast<std::size_t>(dataset.n), 0);

    for (int i = 0; i < dataset.n; ++i) {
        const LeafAssignment a = depth <= 3
            ? assign_one_explicit_tree(dataset, result, i, depth)
            : assign_one_heap_tree(dataset, result, i, depth);

        m.leaf_id[static_cast<std::size_t>(i)] = a.leaf;
        m.leaf_depth[static_cast<std::size_t>(i)] = a.depth;
        m.max_leaf_depth = std::max(m.max_leaf_depth, a.depth);
    }

    return m;
}

double choose2(double x) {
    return x * (x - 1.0) / 2.0;
}

double compute_ari_from_labels(
    const std::vector<double>& labels,
    const std::vector<int>& pred) {

    const int n = static_cast<int>(pred.size());

    if (n <= 1 || static_cast<int>(labels.size()) != n) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    std::map<double, int> label_to_id;
    std::map<int, int> pred_to_id;

    std::vector<int> true_id(static_cast<std::size_t>(n), 0);
    std::vector<int> cluster_id(static_cast<std::size_t>(n), 0);

    for (int i = 0; i < n; ++i) {
        if (!label_to_id.count(labels[static_cast<std::size_t>(i)])) {
            const int id = static_cast<int>(label_to_id.size());
            label_to_id[labels[static_cast<std::size_t>(i)]] = id;
        }

        if (!pred_to_id.count(pred[static_cast<std::size_t>(i)])) {
            const int id = static_cast<int>(pred_to_id.size());
            pred_to_id[pred[static_cast<std::size_t>(i)]] = id;
        }

        true_id[static_cast<std::size_t>(i)] =
            label_to_id[labels[static_cast<std::size_t>(i)]];

        cluster_id[static_cast<std::size_t>(i)] =
            pred_to_id[pred[static_cast<std::size_t>(i)]];
    }

    const int r = static_cast<int>(label_to_id.size());
    const int c = static_cast<int>(pred_to_id.size());

    std::vector<std::vector<int>> table(
        static_cast<std::size_t>(r),
        std::vector<int>(static_cast<std::size_t>(c), 0));

    std::vector<int> row_sum(static_cast<std::size_t>(r), 0);
    std::vector<int> col_sum(static_cast<std::size_t>(c), 0);

    for (int i = 0; i < n; ++i) {
        const int a = true_id[static_cast<std::size_t>(i)];
        const int b = cluster_id[static_cast<std::size_t>(i)];

        ++table[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)];
        ++row_sum[static_cast<std::size_t>(a)];
        ++col_sum[static_cast<std::size_t>(b)];
    }

    double sum_comb = 0.0;
    double sum_rows = 0.0;
    double sum_cols = 0.0;

    for (int i = 0; i < r; ++i) {
        sum_rows += choose2(row_sum[static_cast<std::size_t>(i)]);

        for (int j = 0; j < c; ++j) {
            sum_comb += choose2(
                table[static_cast<std::size_t>(i)]
                     [static_cast<std::size_t>(j)]);
        }
    }

    for (int j = 0; j < c; ++j) {
        sum_cols += choose2(col_sum[static_cast<std::size_t>(j)]);
    }

    const double total = choose2(n);

    if (total <= 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    const double expected = sum_rows * sum_cols / total;
    const double max_index = 0.5 * (sum_rows + sum_cols);
    const double denom = max_index - expected;

    if (std::fabs(denom) <= 1e-15) {
        return std::fabs(sum_comb - max_index) <= 1e-15 ? 1.0 : 0.0;
    }

    return (sum_comb - expected) / denom;
}

double squared_euclidean_x(
    const survtree::Dataset& dataset,
    int i,
    int j) {

    double s = 0.0;

    for (int f = 0; f < dataset.p; ++f) {
        const double a =
            dataset.x[static_cast<std::size_t>(i * dataset.p + f)];

        const double b =
            dataset.x[static_cast<std::size_t>(j * dataset.p + f)];

        const double d = a - b;
        s += d * d;
    }

    return s;
}

double compute_silhouette_x(
    const survtree::Dataset& dataset,
    const std::vector<int>& leaf_id) {

    const int n = dataset.n;

    if (n <= 1 || static_cast<int>(leaf_id.size()) != n) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    std::map<int, int> leaf_to_cluster;

    for (int leaf : leaf_id) {
        if (!leaf_to_cluster.count(leaf)) {
            const int id = static_cast<int>(leaf_to_cluster.size());
            leaf_to_cluster[leaf] = id;
        }
    }

    const int k = static_cast<int>(leaf_to_cluster.size());

    if (k <= 1 || k >= n) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    std::vector<int> cluster(static_cast<std::size_t>(n), 0);
    std::vector<int> cluster_count(static_cast<std::size_t>(k), 0);

    for (int i = 0; i < n; ++i) {
        const int cid = leaf_to_cluster[leaf_id[static_cast<std::size_t>(i)]];
        cluster[static_cast<std::size_t>(i)] = cid;
        ++cluster_count[static_cast<std::size_t>(cid)];
    }

    double total_s = 0.0;

    for (int i = 0; i < n; ++i) {
        std::vector<double> dist_sum(static_cast<std::size_t>(k), 0.0);

        for (int j = 0; j < n; ++j) {
            const double dist = std::sqrt(squared_euclidean_x(dataset, i, j));
            const int cj = cluster[static_cast<std::size_t>(j)];
            dist_sum[static_cast<std::size_t>(cj)] += dist;
        }

        const int ci = cluster[static_cast<std::size_t>(i)];
        const int own_count = cluster_count[static_cast<std::size_t>(ci)];

        double a = 0.0;

        if (own_count > 1) {
            a = dist_sum[static_cast<std::size_t>(ci)] /
                static_cast<double>(own_count - 1);
        }

        double b = std::numeric_limits<double>::infinity();

        for (int c = 0; c < k; ++c) {
            if (c == ci || cluster_count[static_cast<std::size_t>(c)] <= 0) {
                continue;
            }

            const double mean_dist =
                dist_sum[static_cast<std::size_t>(c)] /
                static_cast<double>(cluster_count[static_cast<std::size_t>(c)]);

            b = std::min(b, mean_dist);
        }

        double si = 0.0;

        if (std::isfinite(b)) {
            const double denom = std::max(a, b);
            if (denom > 0.0) {
                si = (b - a) / denom;
            }
        }

        total_s += si;
    }

    return total_s / static_cast<double>(n);
}

void compute_leaf_fraction_metrics(
    const survtree::Dataset& dataset,
    PosthocMetrics* m) {

    if (!m || dataset.n <= 0) {
        return;
    }

    std::map<int, int> counts;

    for (int leaf : m->leaf_id) {
        ++counts[leaf];
    }

    m->num_nonempty_leaves = static_cast<int>(counts.size());

    if (counts.empty()) {
        return;
    }

    int min_count = dataset.n;
    int max_count = 0;

    for (const auto& kv : counts) {
        min_count = std::min(min_count, kv.second);
        max_count = std::max(max_count, kv.second);
    }

    m->min_leaf_fraction =
        static_cast<double>(min_count) / static_cast<double>(dataset.n);

    m->max_leaf_fraction =
        static_cast<double>(max_count) / static_cast<double>(dataset.n);

    m->mean_leaf_fraction =
        1.0 / static_cast<double>(m->num_nonempty_leaves);
}

PosthocMetrics compute_posthoc_metrics(
    const survtree::Dataset& dataset,
    const survtree::SolveResult& result,
    int depth,
    bool compute_metrics,
    int metrics_max_n) {

    PosthocMetrics m = assign_all_leaves(dataset, result, depth);
    m.computed = true;

    compute_leaf_fraction_metrics(dataset, &m);

    m.has_labels =
        static_cast<int>(dataset.y.size()) == dataset.n &&
        !dataset.y.empty();

    if (compute_metrics && m.has_labels) {
        m.ari = compute_ari_from_labels(dataset.y, m.leaf_id);
    }

    if (compute_metrics) {
        if (metrics_max_n == 0 || dataset.n <= metrics_max_n) {
            m.silhouette_x = compute_silhouette_x(dataset, m.leaf_id);
        } else {
            m.silhouette_skipped = true;
        }
    }

    return m;
}

void write_assignments_csv(
    const std::string& path,
    const survtree::Dataset& dataset,
    const std::vector<int>& leaf_id) {

    if (static_cast<int>(leaf_id.size()) != dataset.n) {
        throw std::runtime_error(
            "write_assignments_csv received wrong number of leaf assignments.");
    }

    std::ofstream out(path);

    if (!out) {
        throw std::runtime_error("Cannot open assignments file: " + path);
    }

    const bool has_labels =
        static_cast<int>(dataset.y.size()) == dataset.n &&
        !dataset.y.empty();

    out << "row,leaf";

    if (has_labels) {
        out << ",label";
    }

    out << '\n';

    out << std::setprecision(17);

    for (int i = 0; i < dataset.n; ++i) {
        out << i << ',' << leaf_id[static_cast<std::size_t>(i)];

        if (has_labels) {
            out << ',' << dataset.y[static_cast<std::size_t>(i)];
        }

        out << '\n';
    }
}

double scalar_target_for_prediction(
    const survtree::Dataset& dataset,
    int row) {

    if (dataset.q == 1 &&
        static_cast<int>(dataset.r.size()) == dataset.n) {
        return dataset.r[static_cast<std::size_t>(row)];
    }

    if (static_cast<int>(dataset.y.size()) == dataset.n) {
        return dataset.y[static_cast<std::size_t>(row)];
    }

    throw std::runtime_error(
        "--write-predictions requires a scalar target: q=1 r/z or y.");
}

double weight_for_prediction(
    const survtree::Dataset& dataset,
    int row) {

    if (static_cast<int>(dataset.w.size()) == dataset.n) {
        return dataset.w[static_cast<std::size_t>(row)];
    }

    return 1.0;
}

void write_predictions_csv(
    const std::string& path,
    const survtree::Dataset& dataset,
    const survtree::SolveResult& result,
    const std::vector<int>& leaf_id) {

    if (static_cast<int>(leaf_id.size()) != dataset.n) {
        throw std::runtime_error(
            "write_predictions_csv received wrong number of leaf assignments.");
    }

    if (dataset.q != 1 &&
        static_cast<int>(dataset.y.size()) != dataset.n) {
        throw std::runtime_error(
            "--write-predictions is currently scalar-only. Use q=1 r/z or y.");
    }

    std::map<int, double> weighted_sum;
    std::map<int, double> weight_sum;

    for (int i = 0; i < dataset.n; ++i) {
        const int leaf = leaf_id[static_cast<std::size_t>(i)];
        const double z = scalar_target_for_prediction(dataset, i);
        const double w = weight_for_prediction(dataset, i);

        if (!std::isfinite(z)) {
            throw std::runtime_error(
                "--write-predictions found a non-finite scalar target.");
        }

        if (!std::isfinite(w) || w < 0.0) {
            throw std::runtime_error(
                "--write-predictions found a non-finite or negative weight.");
        }

        if (w > 0.0) {
            weighted_sum[leaf] += w * z;
            weight_sum[leaf] += w;
        }
    }

    std::ofstream out(path);

    if (!out) {
        throw std::runtime_error("Cannot open predictions file: " + path);
    }

    const bool survival = result.survival_mode && result.q == 1;

    if (survival) {
        out << "row,leaf,pred_survival_tau,z,w";
    } else {
        out << "row,leaf,prediction,target,w";
    }

    if (survival && std::isfinite(result.tau)) {
        out << ",tau";
    }

    out << '\n';
    out << std::setprecision(17);

    for (int i = 0; i < dataset.n; ++i) {
        const int leaf = leaf_id[static_cast<std::size_t>(i)];
        const double z = scalar_target_for_prediction(dataset, i);
        const double w = weight_for_prediction(dataset, i);

        double pred = std::numeric_limits<double>::quiet_NaN();
        const auto den_it = weight_sum.find(leaf);

        if (den_it != weight_sum.end() && den_it->second > 0.0) {
            pred = weighted_sum[leaf] / den_it->second;
        }

        out << i << ',' << leaf << ',' << pred << ',' << z << ',' << w;

        if (survival && std::isfinite(result.tau)) {
            out << ',' << result.tau;
        }

        out << '\n';
    }
}

void write_survival_curves_csv(
    const std::string& path,
    const survtree::Dataset& dataset,
    const survtree::SolveResult& result,
    const std::vector<int>& leaf_id) {

    const int K = dataset.num_horizons;

    if (K <= 0 ||
        static_cast<int>(dataset.survival_z.size()) != dataset.n * K ||
        static_cast<int>(dataset.survival_w.size()) != dataset.n * K) {
        throw std::runtime_error(
            "--write-survival-curves requires a multi-horizon survival dataset.");
    }

    if (static_cast<int>(leaf_id.size()) != dataset.n) {
        throw std::runtime_error(
            "write_survival_curves_csv received wrong number of assignments.");
    }

    if (result.num_horizons != K ||
        static_cast<int>(result.leaf_survival_curves.size()) !=
            result.num_leaves * K ||
        static_cast<int>(result.leaf_ids.size()) != result.num_leaves) {
        throw std::runtime_error(
            "SolveResult does not contain complete multi-horizon leaf curves.");
    }

    std::map<int, int> leaf_to_result_index;

    for (int leaf = 0; leaf < result.num_leaves; ++leaf) {
        leaf_to_result_index[
            result.leaf_ids[static_cast<std::size_t>(leaf)]] = leaf;
    }

    std::ofstream out(path);

    if (!out) {
        throw std::runtime_error("Cannot open survival-curves file: " + path);
    }

    out << "row,leaf";
    for (int k = 0; k < K; ++k) out << ",pred_s" << k;
    for (int k = 0; k < K; ++k) out << ",z" << k;
    for (int k = 0; k < K; ++k) out << ",w" << k;
    out << '\n';
    out << std::setprecision(17);

    for (int i = 0; i < dataset.n; ++i) {
        const int code = leaf_id[static_cast<std::size_t>(i)];
        const auto it = leaf_to_result_index.find(code);

        if (it == leaf_to_result_index.end()) {
            throw std::runtime_error(
                "Could not match an assigned leaf to its fitted curve.");
        }

        const int fitted_leaf = it->second;
        out << i << ',' << code;

        for (int k = 0; k < K; ++k) {
            out << ',' << result.leaf_survival_curves[
                static_cast<std::size_t>(fitted_leaf * K + k)];
        }

        for (int k = 0; k < K; ++k) {
            out << ',' << dataset.survival_z[
                static_cast<std::size_t>(i * K + k)];
        }

        for (int k = 0; k < K; ++k) {
            out << ',' << dataset.survival_w[
                static_cast<std::size_t>(i * K + k)];
        }

        out << '\n';
    }
}

void print_posthoc_metrics(const PosthocMetrics& m) {
    std::cout << "posthoc_metrics\n";

    std::cout << "  num_nonempty_leaves="
              << m.num_nonempty_leaves << '\n';

    std::cout << "  max_leaf_depth="
              << m.max_leaf_depth << '\n';

    if (std::isfinite(m.min_leaf_fraction)) {
        std::cout << "  min_leaf_fraction="
                  << m.min_leaf_fraction << '\n';

        std::cout << "  max_leaf_fraction="
                  << m.max_leaf_fraction << '\n';

        std::cout << "  mean_leaf_fraction="
                  << m.mean_leaf_fraction << '\n';
    }

    std::cout << "  labels_available="
              << (m.has_labels ? "true" : "false") << '\n';

    if (std::isfinite(m.ari)) {
        std::cout << "  ari=" << m.ari << '\n';
    } else if (m.has_labels) {
        std::cout << "  ari=nan\n";
    }

    if (std::isfinite(m.silhouette_x)) {
        std::cout << "  silhouette_x=" << m.silhouette_x << '\n';
    } else if (m.silhouette_skipped) {
        std::cout << "  silhouette_x=skipped\n";
    } else {
        std::cout << "  silhouette_x=nan\n";
    }
}

int main(int argc, char** argv) {
    try {
        std::string csv_path;
        std::string warm_start_arg;
        std::string write_assignments_path;
        std::string write_predictions_path;
        std::string write_survival_curves_path;
        std::vector<double> time_grid_cli;
        std::vector<double> time_weights_cli;
        bool compute_metrics = false;
        int metrics_max_n = 5000;

        int target_index_cli = -1;
        int depth = 2;
        double lambda = 0.0;
        int min_samples_leaf = 1;
        double min_weight_leaf = 0.0;
        double tau = std::numeric_limits<double>::quiet_NaN();
        int max_root_batch_size = 0;
        double bound_tolerance = 1e-9;
        int bound_threads = 0;
        std::string time_block_partition = "singleton";
        survtree::TimeBlockBoundMode time_block_bound_mode =
            survtree::TimeBlockBoundMode::None;

        bool auto_objective = true;
        bool backend_explicit = false;
        bool self_test_survival = false;

        survtree::ObjectiveMode objective_mode =
            survtree::ObjectiveMode::SpectralSSE;

        survtree::BackendMode backend = survtree::BackendMode::CUDA;
        survtree::SolveMode solve_mode = survtree::SolveMode::Exact;

        bool ncut_corrected = false;
        bool use_eig_pruning_lb = false;
        bool verify_cpu_small = false;
        bool print_leaves = false;
        bool survival_mode = false;
        bool verbose = false;

        for (int i = 1; i < argc; ++i) {
            const std::string arg(argv[i]);

            if (arg == "--help" || arg == "-h") {
                show_solver_options(argv[0]);
                return 0;
            }

            if (arg == "--csv") {
                require_arg_value(i, argc, arg);
                csv_path = argv[++i];
                continue;
            }

            if (arg == "--target-index") {
                require_arg_value(i, argc, arg);

                target_index_cli = std::stoi(argv[++i]);

                if (target_index_cli < 1) {
                    throw std::invalid_argument(
                        "--target-index is 1-based and must be >= 1");
                }

                continue;
            }

            if (arg == "--depth") {
                require_arg_value(i, argc, arg);

                depth = std::stoi(argv[++i]);

                if (depth < 2 || depth > 6) {
                    throw std::invalid_argument(
                        "--depth must be one of 2,3,4,5,6");
                }

                continue;
            }

            if (arg == "--lambda") {
                require_arg_value(i, argc, arg);

                lambda = std::stod(argv[++i]);

                if (!std::isfinite(lambda) || lambda < 0.0) {
                    throw std::invalid_argument(
                        "--lambda must be finite and nonnegative");
                }

                continue;
            }

            if (arg == "--min-samples-leaf") {
                require_arg_value(i, argc, arg);

                min_samples_leaf = std::stoi(argv[++i]);

                if (min_samples_leaf < 1) {
                    throw std::invalid_argument(
                        "--min-samples-leaf must be >= 1");
                }

                continue;
            }

            if (arg == "--min-weight-leaf") {
                require_arg_value(i, argc, arg);

                min_weight_leaf = std::stod(argv[++i]);

                if (!std::isfinite(min_weight_leaf) || min_weight_leaf < 0.0) {
                    throw std::invalid_argument(
                        "--min-weight-leaf must be finite and >= 0");
                }

                continue;
            }

            if (arg == "--tau") {
                require_arg_value(i, argc, arg);

                tau = std::stod(argv[++i]);

                if (!std::isfinite(tau)) {
                    throw std::invalid_argument("--tau must be finite");
                }

                continue;
            }

            if (arg == "--time-grid") {
                require_arg_value(i, argc, arg);
                time_grid_cli = parse_double_list(argv[++i], arg);
                continue;
            }

            if (arg == "--time-weights") {
                require_arg_value(i, argc, arg);
                time_weights_cli = parse_double_list(argv[++i], arg);
                continue;
            }

            if (arg == "--time-block-bound") {
                require_arg_value(i, argc, arg);
                time_block_bound_mode =
                    parse_time_block_bound_mode(argv[++i]);
                continue;
            }

            if (arg == "--time-blocks") {
                require_arg_value(i, argc, arg);
                time_block_partition = lower_copy(argv[++i]);

                if (time_block_partition != "singleton") {
                    throw std::invalid_argument(
                        "First time-block patch supports only "
                        "--time-blocks singleton.");
                }
                continue;
            }

            if (arg == "--bound-tol") {
                require_arg_value(i, argc, arg);
                bound_tolerance = std::stod(argv[++i]);

                if (!std::isfinite(bound_tolerance) ||
                    bound_tolerance < 0.0) {
                    throw std::invalid_argument(
                        "--bound-tol must be finite and nonnegative.");
                }
                continue;
            }

            if (arg == "--bound-threads") {
                require_arg_value(i, argc, arg);
                bound_threads = std::stoi(argv[++i]);

                if (bound_threads < 0) {
                    throw std::invalid_argument(
                        "--bound-threads must be nonnegative.");
                }
                continue;
            }

            if (arg == "--survival") {
                survival_mode = true;
                objective_mode = survtree::ObjectiveMode::SpectralSSE;
                auto_objective = false;
                continue;
            }

            if (arg == "--max-root-batch-size") {
                require_arg_value(i, argc, arg);
                max_root_batch_size = std::stoi(argv[++i]);
                continue;
            }

            if (arg == "--warm-start") {
                require_arg_value(i, argc, arg);
                warm_start_arg = argv[++i];
                continue;
            }

            if (arg == "--objective") {
                require_arg_value(i, argc, arg);
                const std::string objective_arg(argv[++i]);
                objective_mode =
                    parse_objective_mode(objective_arg, &auto_objective);
                if (is_survival_objective_alias(objective_arg)) {
                    survival_mode = true;
                    auto_objective = false;
                }
                continue;
            }

            if (arg == "--backend") {
                require_arg_value(i, argc, arg);
                backend = parse_backend_mode(argv[++i]);
                backend_explicit = true;
                continue;
            }

            if (arg == "--mode") {
                require_arg_value(i, argc, arg);
                solve_mode = parse_solve_mode(argv[++i]);
                continue;
            }

            if (arg == "--ncut-corrected") {
                ncut_corrected = true;
                objective_mode = survtree::ObjectiveMode::NCutVariableLeaf;
                auto_objective = false;
                continue;
            }

            if (arg == "--eig-pruning-lb") {
                use_eig_pruning_lb = true;
                continue;
            }

            if (arg == "--verify-cpu-small") {
                verify_cpu_small = true;
                continue;
            }

            if (arg == "--print-leaves") {
                print_leaves = true;
                continue;
            }

            if (arg == "--metrics") {
                compute_metrics = true;
                continue;
            }

            if (arg == "--metrics-max-n") {
                require_arg_value(i, argc, arg);
                metrics_max_n = std::stoi(argv[++i]);

                if (metrics_max_n < 0) {
                    throw std::invalid_argument("--metrics-max-n must be >= 0");
                }

                continue;
            }

            if (arg == "--write-assignments") {
                require_arg_value(i, argc, arg);
                write_assignments_path = argv[++i];
                continue;
            }

            if (arg == "--write-predictions") {
                require_arg_value(i, argc, arg);
                write_predictions_path = argv[++i];
                continue;
            }

            if (arg == "--write-survival-curves") {
                require_arg_value(i, argc, arg);
                write_survival_curves_path = argv[++i];
                continue;
            }

            if (arg == "--self-test-survival") {
                self_test_survival = true;
                continue;
            }

            if (arg == "--verbose") {
                verbose = true;
                continue;
            }

            if (arg == "--cpu-reference") {
                backend = survtree::BackendMode::CPUReference;
                backend_explicit = true;
                continue;
            }

            if (arg == "--cuda") {
                backend = survtree::BackendMode::CUDA;
                backend_explicit = true;
                continue;
            }

            throw std::invalid_argument("Unknown argument: " + arg);
        }

        if (self_test_survival) {
            survtree::run_survival_curve_self_tests();
            std::cout << "self_test_survival: PASS\n";

            if (csv_path.empty()) {
                return 0;
            }
        }

        if (csv_path.empty()) {
            throw std::invalid_argument("Missing required argument: --csv <path>");
        }

        if (use_eig_pruning_lb) {
            throw std::invalid_argument(
                "--eig-pruning-lb requested, but current kernels do not implement "
                "certified eigenvalue lower-bound pruning. Remove this flag until "
                "the lower-bound path is implemented inside depth2/depth3/depth456 kernels.");
        }

        const int target_index_zero_based =
            target_index_cli < 0 ? -1 : target_index_cli - 1;

        survtree::Dataset dataset =
            survtree::read_tree_training_csv(csv_path, target_index_zero_based);

        const bool dataset_is_spectral =
            survtree::dataset_has_spectral_target(dataset);
        const bool dataset_is_survival_curve =
            survtree::dataset_has_survival_curve_target(dataset);

        if (!time_grid_cli.empty()) {
            if (!dataset_is_survival_curve ||
                static_cast<int>(time_grid_cli.size()) != dataset.num_horizons) {
                throw std::invalid_argument(
                    "--time-grid must have exactly K values for a multi-horizon dataset.");
            }

            for (int k = 0; k < dataset.num_horizons; ++k) {
                if (!std::isfinite(time_grid_cli[static_cast<std::size_t>(k)]) ||
                    (k > 0 &&
                     !(time_grid_cli[static_cast<std::size_t>(k - 1)] <
                       time_grid_cli[static_cast<std::size_t>(k)]))) {
                    throw std::invalid_argument(
                        "--time-grid must be finite and strictly increasing.");
                }
            }

            dataset.time_grid = time_grid_cli;
        }

        if (!time_weights_cli.empty()) {
            if (!dataset_is_survival_curve ||
                static_cast<int>(time_weights_cli.size()) != dataset.num_horizons) {
                throw std::invalid_argument(
                    "--time-weights must have exactly K values for a multi-horizon dataset.");
            }

            for (double alpha : time_weights_cli) {
                if (!std::isfinite(alpha) || !(alpha > 0.0)) {
                    throw std::invalid_argument(
                        "--time-weights values must be finite and strictly positive.");
                }
            }

            dataset.time_weights = time_weights_cli;
        }

        if (auto_objective) {
            if (dataset_is_survival_curve) {
                objective_mode =
                    survtree::ObjectiveMode::SurvivalMultiHorizonMonotone;
                survival_mode = true;
            } else {
                objective_mode = dataset_is_spectral
                    ? survtree::ObjectiveMode::SpectralSSE
                    : survtree::ObjectiveMode::Regression;
            }
        }

        if (ncut_corrected) {
            objective_mode = survtree::ObjectiveMode::NCutVariableLeaf;
        }

        const bool multihorizon_objective =
            is_survival_curve_objective(objective_mode);

        if (multihorizon_objective) {
            survival_mode = true;

            if (!dataset_is_survival_curve) {
                throw std::invalid_argument(
                    "Multi-horizon survival objective requires indexed z0,z1,... "
                    "columns and optional matching w0,w1,... columns.");
            }

            if (!backend_explicit) {
                backend = survtree::BackendMode::CUDA;
            }
        } else {
            if (dataset_is_survival_curve) {
                throw std::invalid_argument(
                    "A multi-horizon z*/w* dataset requires one of the "
                    "survival-multihorizon objective modes.");
            }

            if (objective_mode != survtree::ObjectiveMode::Regression &&
                !dataset_is_spectral) {
                throw std::invalid_argument(
                    "Spectral objective requested, but dataset has no r* columns.");
            }

            if (objective_mode == survtree::ObjectiveMode::Regression &&
                dataset.y.empty()) {
                throw std::invalid_argument(
                    "Regression objective requested, but dataset has no y target.");
            }
        }

        if (time_block_bound_mode !=
            survtree::TimeBlockBoundMode::None) {

            if (!multihorizon_objective ||
                objective_mode !=
                    survtree::ObjectiveMode::SurvivalMultiHorizonMonotone ||
                depth != 2 ||
                backend != survtree::BackendMode::CUDA ||
                solve_mode != survtree::SolveMode::Exact) {
                throw std::invalid_argument(
                    "--time-block-bound requires depth-2 exact CUDA "
                    "with survival-multihorizon-monotone.");
            }

            if (time_block_partition != "singleton") {
                throw std::invalid_argument(
                    "Only singleton time blocks are implemented.");
            }
        }

        if (objective_mode == survtree::ObjectiveMode::Regression &&
            dataset_is_spectral && verbose) {
            std::cerr
                << "Warning: dataset contains r* columns, but objective=regression "
                << "was requested. The legacy y target will be used.\n";
        }

        std::optional<survtree::WarmStartTree> warm_start = std::nullopt;

        if (!warm_start_arg.empty()) {
            if (depth >= 4 && depth <= 6) {
                throw std::invalid_argument(
                    "--warm-start for generic depth4/5/6 trees is not implemented yet. "
                    "Remove --warm-start for exact depth4/5/6.");
            }

            const std::vector<std::string> warm_tokens =
                split_comma_separated(warm_start_arg);

            if (depth == 2 && warm_tokens.size() == 14) {
                throw std::invalid_argument(
                    "--warm-start has 14 values, which is depth-3 format, "
                    "but --depth=2 was requested.");
            }

            survtree::WarmStartTree parsed{};
            std::string parse_err;

            if (!decode_initial_tree(warm_start_arg, &parsed, &parse_err)) {
                throw std::invalid_argument(
                    "Invalid --warm-start: " + parse_err);
            }

            warm_start = parsed;
        }

        survtree::SolverOptions options{};

        options.depth = depth;
        options.lambda = lambda;
        options.min_samples_leaf = min_samples_leaf;
        options.min_weight_leaf = min_weight_leaf;
        options.survival_mode = survival_mode;
        options.tau = tau;
        options.time_grid = dataset.time_grid;
        options.time_weights = dataset.time_weights;
        options.time_block_bound_mode = time_block_bound_mode;
        options.bound_tolerance = bound_tolerance;
        options.bound_threads = bound_threads;
        options.mode = solve_mode;
        options.objective_mode = objective_mode;
        options.backend = backend;
        options.ncut_corrected =
            ncut_corrected ||
            objective_mode == survtree::ObjectiveMode::NCutVariableLeaf;
        options.use_eig_pruning_lb = false;
        options.verify_cpu_small = verify_cpu_small;
        options.print_leaves = print_leaves;
        options.verbose = verbose;
        options.max_root_batch_size = max_root_batch_size;

        if (verbose) {
            std::cerr
                << "dataset=" << dataset.name << '\n'
                << "n=" << dataset.n
                << " p=" << dataset.p
                << " q=" << dataset.q
                << " spectral=" << (dataset_is_spectral ? "true" : "false")
                << " multihorizon_survival="
                << (dataset_is_survival_curve ? "true" : "false")
                << '\n'
                << "depth=" << depth
                << " objective="
                << survtree::objective_mode_to_string(objective_mode)
                << " core_objective="
                << (multihorizon_objective
                        ? (objective_mode == survtree::ObjectiveMode::SurvivalMultiHorizonMonotone
                               ? "multi_horizon_ipcw_brier_monotone_pava"
                               : "multi_horizon_ipcw_brier_unconstrained")
                        : (dataset.q == 1
                               ? "weighted_scalar_sse"
                               : "weighted_multioutput_sse"))
                << " backend="
                << survtree::backend_mode_to_string(backend)
                << " mode="
                << survtree::solve_mode_to_string(solve_mode)
                << " lambda=" << lambda
                << " lambda_eff="
                << survtree::effective_lambda_from_options(options)
                << " min_samples_leaf=" << min_samples_leaf
                << " min_weight_leaf=" << min_weight_leaf
                << " survival_mode=" << (survival_mode ? "true" : "false")
                << " tau=" << tau
                << " time_block_bound="
                << time_block_bound_mode_name(time_block_bound_mode)
                << " time_blocks=" << time_block_partition
                << " bound_tol=" << bound_tolerance
                << " bound_threads=" << bound_threads
                << " max_root_batch_size=" << max_root_batch_size
                << '\n';

            if (warm_start.has_value()) {
                std::cerr << "warm_start=provided\n";
            }
        }

        const auto t0 = std::chrono::steady_clock::now();

        survtree::SolveResult result =
            run_solver(dataset, depth, warm_start, options);

        const auto t1 = std::chrono::steady_clock::now();

        const double elapsed_ms =
            std::chrono::duration_cast<
                std::chrono::duration<double, std::milli>>(t1 - t0)
                .count();

        fill_main_side_result_defaults(
            &result,
            warm_start,
            depth,
            options,
            objective_mode,
            backend,
            elapsed_ms);

        PosthocMetrics posthoc{};

        if (compute_metrics ||
            !write_assignments_path.empty() ||
            !write_predictions_path.empty() ||
            !write_survival_curves_path.empty()) {

            posthoc = compute_posthoc_metrics(
                dataset,
                result,
                depth,
                compute_metrics,
                metrics_max_n);

            if (!write_assignments_path.empty()) {
                write_assignments_csv(
                    write_assignments_path,
                    dataset,
                    posthoc.leaf_id);
            }

            if (!write_predictions_path.empty()) {
                if (multihorizon_objective) {
                    write_survival_curves_csv(
                        write_predictions_path,
                        dataset,
                        result,
                        posthoc.leaf_id);
                } else {
                    write_predictions_csv(
                        write_predictions_path,
                        dataset,
                        result,
                        posthoc.leaf_id);
                }
            }

            if (!write_survival_curves_path.empty()) {
                write_survival_curves_csv(
                    write_survival_curves_path,
                    dataset,
                    result,
                    posthoc.leaf_id);
            }
        }

        if (verify_cpu_small) {
            verify_against_cpu_oracle(
                dataset,
                depth,
                warm_start,
                options,
                &result,
                verbose);
        }

        survtree::print_result(result, "solve_result");

        print_generic_heap_config(result);
        print_main_side_diagnostics(result);

        if (compute_metrics ||
            !write_assignments_path.empty() ||
            !write_predictions_path.empty() ||
            !write_survival_curves_path.empty()) {
            print_posthoc_metrics(posthoc);
        }

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        std::cerr << "Use --help for usage.\n";
        return 1;
    }
}

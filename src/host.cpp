#include "solver.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace survtree {

namespace {

std::string strip_field_whitespace(const std::string& s) {
    std::size_t first = 0;

    while (first < s.size() &&
           std::isspace(static_cast<unsigned char>(s[first])) != 0) {
        ++first;
    }

    std::size_t last = s.size();

    while (last > first &&
           std::isspace(static_cast<unsigned char>(s[last - 1])) != 0) {
        --last;
    }

    return s.substr(first, last - first);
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

std::string strip_quotes_copy(const std::string& raw) {
    std::string s = strip_field_whitespace(raw);

    if (s.size() >= 2) {
        const char a = s.front();
        const char b = s.back();

        if ((a == '"' && b == '"') ||
            (a == '\'' && b == '\'')) {
            return s.substr(1, s.size() - 2);
        }
    }

    return s;
}

std::vector<std::string> tokenize_csv_record(const std::string& line) {
    std::vector<std::string> tokens;
    std::string cur;
    bool in_quotes = false;
    char quote_char = '\0';

    for (std::size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];

        if ((c == '"' || c == '\'') &&
            (!in_quotes || c == quote_char)) {

            if (in_quotes && i + 1 < line.size() && line[i + 1] == c) {
                cur.push_back(c);
                ++i;
                continue;
            }

            in_quotes = !in_quotes;
            quote_char = in_quotes ? c : '\0';
            cur.push_back(c);
            continue;
        }

        if (c == ',' && !in_quotes) {
            tokens.push_back(strip_quotes_copy(cur));
            cur.clear();
            continue;
        }

        cur.push_back(c);
    }

    tokens.push_back(strip_quotes_copy(cur));
    return tokens;
}

bool read_numeric_field(const std::string& raw, double& value) {
    const std::string s = strip_field_whitespace(raw);

    if (s.empty()) {
        return false;
    }

    std::size_t pos = 0;

    try {
        value = std::stod(s, &pos);
    } catch (...) {
        return false;
    }

    while (pos < s.size() &&
           std::isspace(static_cast<unsigned char>(s[pos])) != 0) {
        ++pos;
    }

    return pos == s.size();
}

bool starts_with(const std::string& s, const std::string& prefix) {
    return s.size() >= prefix.size() &&
           s.compare(0, prefix.size(), prefix) == 0;
}

bool all_digits_from(const std::string& s, std::size_t pos) {
    if (pos >= s.size()) {
        return false;
    }

    for (std::size_t i = pos; i < s.size(); ++i) {
        if (std::isdigit(static_cast<unsigned char>(s[i])) == 0) {
            return false;
        }
    }

    return true;
}

bool is_indexed_name(
    const std::string& s,
    const std::string& prefix,
    bool allow_exact) {

    if (allow_exact && s == prefix) {
        return true;
    }

    if (!starts_with(s, prefix)) {
        return false;
    }

    std::size_t pos = prefix.size();

    if (pos < s.size() && s[pos] == '_') {
        ++pos;
    }

    return all_digits_from(s, pos);
}

bool is_weight_header(const std::string& raw) {
    const std::string h = lower_copy(strip_field_whitespace(raw));

    return h == "w" ||
           h == "weight" ||
           h == "weights" ||
           h == "omega" ||
           h == "d" ||
           h == "degree" ||
           h == "degrees";
}

bool parse_indexed_name(
    const std::string& raw,
    const std::vector<std::string>& prefixes,
    int* index_out) {

    if (!index_out) {
        return false;
    }

    const std::string h = lower_copy(strip_field_whitespace(raw));

    for (const std::string& prefix : prefixes) {
        if (!starts_with(h, prefix)) {
            continue;
        }

        std::size_t pos = prefix.size();

        if (pos < h.size() && h[pos] == '_') {
            ++pos;
        }

        if (!all_digits_from(h, pos)) {
            continue;
        }

        try {
            *index_out = std::stoi(h.substr(pos));
            return *index_out >= 0;
        } catch (...) {
            return false;
        }
    }

    return false;
}

bool is_survival_z_header(const std::string& raw, int* index_out) {
    return parse_indexed_name(raw, {"z", "survival_z"}, index_out);
}

bool is_survival_w_header(const std::string& raw, int* index_out) {
    return parse_indexed_name(
        raw,
        {"w", "weight", "omega", "ipcw"},
        index_out);
}

bool is_x_header(const std::string& raw) {
    const std::string h = lower_copy(strip_field_whitespace(raw));

    return is_indexed_name(h, "x", true) ||
           is_indexed_name(h, "feat", false) ||
           is_indexed_name(h, "feature", false) ||
           is_indexed_name(h, "var", false) ||
           is_indexed_name(h, "cov", false);
}

bool is_y_header(const std::string& raw) {
    const std::string h = lower_copy(strip_field_whitespace(raw));

    return h == "y" ||
           h == "target" ||
           h == "response" ||
           h == "label" ||
           is_indexed_name(h, "y", false) ||
           is_indexed_name(h, "target", false) ||
           is_indexed_name(h, "response", false);
}

bool is_r_header(const std::string& raw) {
    const std::string h = lower_copy(strip_field_whitespace(raw));

    return h == "r" ||
           h == "emb" ||
           h == "embed" ||
           is_indexed_name(h, "r", false) ||
           is_indexed_name(h, "emb", false) ||
           is_indexed_name(h, "embed", false) ||
           is_indexed_name(h, "spectral", false);
}

bool contains_col(const std::vector<int>& cols, int col) {
    return std::find(cols.begin(), cols.end(), col) != cols.end();
}

int choose_y_column(const std::vector<int>& y_cols, int target_index) {
    if (y_cols.empty()) {
        return -1;
    }

    if (target_index >= 0) {
        if (target_index >= static_cast<int>(y_cols.size())) {
            throw std::runtime_error(
                "target-index is outside the available y* columns.");
        }

        return y_cols[static_cast<std::size_t>(target_index)];
    }

    return y_cols.front();
}

void append_all_except_one_as_x(
    int width,
    int excluded_col,
    std::vector<int>* x_cols) {

    x_cols->clear();

    for (int j = 0; j < width; ++j) {
        if (j != excluded_col) {
            x_cols->push_back(j);
        }
    }
}

void append_non_reserved_columns_as_x(
    int width,
    const std::vector<int>& y_cols,
    const std::vector<int>& r_cols,
    int w_col,
    std::vector<int>* x_cols) {

    x_cols->clear();

    for (int j = 0; j < width; ++j) {
        if (j == w_col) {
            continue;
        }

        if (contains_col(y_cols, j)) {
            continue;
        }

        if (contains_col(r_cols, j)) {
            continue;
        }

        x_cols->push_back(j);
    }
}

void validate_base_dataset(const Dataset& dataset) {
    if (dataset.n <= 0) {
        throw std::runtime_error("Dataset has n <= 0.");
    }

    if (dataset.p <= 0) {
        throw std::runtime_error("Dataset has p <= 0.");
    }

    if (static_cast<int>(dataset.x.size()) != dataset.n * dataset.p) {
        throw std::runtime_error("Dataset.x has inconsistent size.");
    }

    const bool survival_curve =
        dataset.num_horizons > 0 || !dataset.survival_z.empty();

    if (survival_curve) {
        const int K = dataset.num_horizons;

        if (K <= 0 || K > MAX_Q) {
            throw std::runtime_error(
                "Dataset num_horizons must satisfy 1 <= K <= MAX_Q.");
        }

        if (static_cast<int>(dataset.survival_z.size()) != dataset.n * K) {
            throw std::runtime_error(
                "Dataset.survival_z has inconsistent size.");
        }

        if (!dataset.survival_w.empty() &&
            static_cast<int>(dataset.survival_w.size()) != dataset.n * K) {
            throw std::runtime_error(
                "Dataset.survival_w has inconsistent size.");
        }

        if (!dataset.time_weights.empty() &&
            static_cast<int>(dataset.time_weights.size()) != K) {
            throw std::runtime_error(
                "Dataset.time_weights has inconsistent size.");
        }

        if (!dataset.time_grid.empty() &&
            static_cast<int>(dataset.time_grid.size()) != K) {
            throw std::runtime_error(
                "Dataset.time_grid has inconsistent size.");
        }
    } else {
        if (dataset.q <= 0 || dataset.q > MAX_Q) {
            throw std::runtime_error("Dataset q must satisfy 1 <= q <= MAX_Q.");
        }

        if (!dataset.r.empty() &&
            static_cast<int>(dataset.r.size()) != dataset.n * dataset.q) {
            throw std::runtime_error("Dataset.r has inconsistent size.");
        }

        if (!dataset.w.empty() &&
            static_cast<int>(dataset.w.size()) != dataset.n) {
            throw std::runtime_error("Dataset.w has inconsistent size.");
        }
    }

    if (!dataset.y.empty() &&
        static_cast<int>(dataset.y.size()) != dataset.n) {
        throw std::runtime_error("Dataset.y has inconsistent size.");
    }
}

void finalize_dataset(Dataset* dataset) {
    if (!dataset) {
        throw std::runtime_error("finalize_dataset received null dataset.");
    }

    validate_base_dataset(*dataset);

    const bool survival_curve =
        dataset->num_horizons > 0 || !dataset->survival_z.empty();

    if (survival_curve) {
        const int K = dataset->num_horizons;
        dataset->q = K;

        if (dataset->survival_w.empty()) {
            dataset->survival_w.assign(
                static_cast<std::size_t>(dataset->n * K),
                1.0);
        }

        if (dataset->time_weights.empty()) {
            dataset->time_weights.assign(
                static_cast<std::size_t>(K),
                1.0);
        }

        validate_base_dataset(*dataset);

        for (int i = 0; i < dataset->n; ++i) {
            for (int j = 0; j < dataset->p; ++j) {
                const double xij =
                    dataset->x[static_cast<std::size_t>(i * dataset->p + j)];

                if (!std::isfinite(xij)) {
                    throw std::runtime_error(
                        "Dataset.x contains a non-finite value.");
                }
            }

            for (int k = 0; k < K; ++k) {
                const std::size_t idx =
                    static_cast<std::size_t>(i * K + k);

                const double wik = dataset->survival_w[idx];
                double zik = dataset->survival_z[idx];

                if (!std::isfinite(wik) || wik < 0.0) {
                    throw std::runtime_error(
                        "All multi-horizon weights must be finite and nonnegative.");
                }

                if (wik == 0.0 && !std::isfinite(zik)) {
                    dataset->survival_z[idx] = 0.0;
                    zik = 0.0;
                }

                if (!std::isfinite(zik) || zik < 0.0 || zik > 1.0) {
                    throw std::runtime_error(
                        "Multi-horizon z entries must lie in [0,1]; "
                        "non-finite z is allowed only when its weight is zero.");
                }
            }

            for (int k = 0; k + 1 < K; ++k) {
                const std::size_t a = static_cast<std::size_t>(i * K + k);
                const std::size_t b = a + 1;

                if (dataset->survival_w[a] > 0.0 &&
                    dataset->survival_w[b] > 0.0 &&
                    dataset->survival_z[a] + 1e-12 < dataset->survival_z[b]) {
                    throw std::runtime_error(
                        "Observed survival indicators must be nonincreasing "
                        "across horizons whenever both weights are positive.");
                }
            }
        }

        for (double alpha : dataset->time_weights) {
            if (!std::isfinite(alpha) || !(alpha > 0.0)) {
                throw std::runtime_error(
                    "All time weights must be finite and strictly positive.");
            }
        }

        if (!dataset->time_grid.empty()) {
            for (int k = 0; k < K; ++k) {
                const double tau =
                    dataset->time_grid[static_cast<std::size_t>(k)];

                if (!std::isfinite(tau)) {
                    throw std::runtime_error(
                        "All time-grid values must be finite.");
                }

                if (k > 0 &&
                    !(dataset->time_grid[static_cast<std::size_t>(k - 1)] < tau)) {
                    throw std::runtime_error(
                        "The time grid must be strictly increasing.");
                }
            }
        }

        dataset->r.clear();
        dataset->w.clear();
        dataset->wr.clear();
        dataset->wnorm2.clear();
        dataset->legacy_scalar_target = false;
        return;
    }

    if (dataset->r.empty()) {
        if (dataset->y.empty()) {
            throw std::runtime_error(
                "Dataset must contain either spectral r columns or legacy y.");
        }

        dataset->q = 1;
        dataset->r.assign(dataset->y.begin(), dataset->y.end());
        dataset->legacy_scalar_target = true;
    }

    if (dataset->w.empty()) {
        dataset->w.assign(static_cast<std::size_t>(dataset->n), 1.0);
    }

    validate_base_dataset(*dataset);

    dataset->wr.assign(
        static_cast<std::size_t>(dataset->n * dataset->q),
        0.0);

    dataset->wnorm2.assign(
        static_cast<std::size_t>(dataset->n),
        0.0);

    for (int i = 0; i < dataset->n; ++i) {
        for (int j = 0; j < dataset->p; ++j) {
            const double xij =
                dataset->x[static_cast<std::size_t>(i * dataset->p + j)];

            if (!std::isfinite(xij)) {
                throw std::runtime_error(
                    "Dataset.x contains a non-finite value.");
            }
        }

        if (!dataset->y.empty()) {
            const double yi = dataset->y[static_cast<std::size_t>(i)];

            if (!std::isfinite(yi)) {
                throw std::runtime_error(
                    "Dataset.y contains a non-finite value.");
            }
        }

        const double wi = dataset->w[static_cast<std::size_t>(i)];

        if (!std::isfinite(wi) || wi < 0.0) {
            throw std::runtime_error(
                "All weights must be finite and nonnegative; "
                "zero weights are dropped by solver normalization.");
        }

        double norm2 = 0.0;

        for (int a = 0; a < dataset->q; ++a) {
            const std::size_t idx =
                static_cast<std::size_t>(i * dataset->q + a);

            const double ria = dataset->r[idx];

            if (!std::isfinite(ria)) {
                throw std::runtime_error(
                    "Dataset.r contains a non-finite value.");
            }

            dataset->wr[idx] = wi * ria;
            norm2 += ria * ria;
        }

        dataset->wnorm2[static_cast<std::size_t>(i)] = wi * norm2;
    }
}

void print_split_line(
    const char* label,
    int feature,
    double threshold) {

    std::cout << "  " << label << "_feature=" << feature << '\n';
    std::cout << "  " << label << "_threshold=" << threshold << '\n';
}

void print_vector_int(
    const char* label,
    const std::vector<int>& v) {

    std::cout << "  " << label << "=";

    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i > 0) std::cout << ',';
        std::cout << v[i];
    }

    std::cout << '\n';
}

void print_vector_double(
    const char* label,
    const std::vector<double>& v) {

    std::cout << "  " << label << "=";

    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i > 0) std::cout << ',';
        std::cout << v[i];
    }

    std::cout << '\n';
}

}

double effective_lambda_from_options(const SolverOptions& options) {
    if (!std::isfinite(options.lambda) || options.lambda < 0.0) {
        throw std::invalid_argument(
            "lambda must be finite and nonnegative.");
    }

    double lambda_eff = options.lambda;

    if (options.objective_mode == ObjectiveMode::NCutVariableLeaf ||
        options.ncut_corrected) {
        lambda_eff += 1.0;
    }

    return lambda_eff;
}

const char* objective_mode_to_string(ObjectiveMode mode) {
    switch (mode) {
        case ObjectiveMode::Regression:
            return "regression";
        case ObjectiveMode::SpectralSSE:
            return "spectral_sse";
        case ObjectiveMode::NCutVariableLeaf:
            return "ncut_variable_leaf";
        case ObjectiveMode::SurvivalMultiHorizonUnconstrained:
            return "survival_multihorizon_unconstrained";
        case ObjectiveMode::SurvivalMultiHorizonMonotone:
            return "survival_multihorizon_monotone";
        default:
            return "unknown";
    }
}

const char* backend_mode_to_string(BackendMode mode) {
    switch (mode) {
        case BackendMode::CUDA:
            return "cuda";
        case BackendMode::CPUReference:
            return "cpu_reference";
        default:
            return "unknown";
    }
}

const char* solve_mode_to_string(SolveMode mode) {
    switch (mode) {
        case SolveMode::Exact:
            return "exact";
        case SolveMode::Heuristic:
            return "heuristic";
        default:
            return "unknown";
    }
}

bool dataset_has_spectral_target(const Dataset& dataset) {
    return !dataset.r.empty() &&
           !dataset.legacy_scalar_target &&
           dataset.q > 0 &&
           static_cast<int>(dataset.r.size()) == dataset.n * dataset.q;
}

bool dataset_has_survival_curve_target(const Dataset& dataset) {
    return dataset.num_horizons > 0 &&
           dataset.num_horizons <= MAX_Q &&
           static_cast<int>(dataset.survival_z.size()) ==
               dataset.n * dataset.num_horizons &&
           static_cast<int>(dataset.survival_w.size()) ==
               dataset.n * dataset.num_horizons;
}

Dataset read_tree_training_csv(
    const std::string& path,
    int target_index) {

    std::ifstream input(path);

    if (!input) {
        throw std::runtime_error("Cannot open CSV file: " + path);
    }

    Dataset dataset{};
    dataset.name = "csv:" + path;

    std::string line;
    std::vector<std::string> header;
    std::vector<std::vector<double>> rows;
    bool header_detected = false;

    while (std::getline(input, line)) {
        line = strip_field_whitespace(line);

        if (line.empty() || line[0] == '#') {
            continue;
        }

        const std::vector<std::string> tokens = tokenize_csv_record(line);

        if (tokens.empty()) {
            continue;
        }

        std::vector<double> values;
        values.reserve(tokens.size());
        bool numeric_row = true;

        for (const std::string& token : tokens) {
            double value = 0.0;

            if (!read_numeric_field(token, value)) {
                numeric_row = false;
                break;
            }

            values.push_back(value);
        }

        if (rows.empty() && !header_detected && !numeric_row) {
            header = tokens;
            header_detected = true;
            continue;
        }

        if (!numeric_row) {
            throw std::runtime_error(
                "CSV contains a non-numeric row after the header.");
        }

        rows.push_back(values);
    }

    if (rows.empty()) {
        throw std::runtime_error("CSV produced an empty dataset.");
    }

    const int width = static_cast<int>(rows.front().size());

    if (width < 2) {
        throw std::runtime_error(
            "CSV row must contain at least one feature and one target column.");
    }

    for (const std::vector<double>& row : rows) {
        if (static_cast<int>(row.size()) != width) {
            throw std::runtime_error("CSV row has inconsistent column count.");
        }
    }

    std::vector<int> x_cols;
    std::vector<int> y_cols;
    std::vector<int> r_cols;
    std::vector<std::pair<int, int>> z_indexed_cols;
    std::vector<std::pair<int, int>> w_indexed_cols;
    int scalar_z_col = -1;
    int w_col = -1;

    if (header_detected) {
        if (static_cast<int>(header.size()) != width) {
            throw std::runtime_error(
                "CSV header has different column count than data rows.");
        }

        for (int j = 0; j < width; ++j) {
            const std::string h =
                lower_copy(strip_field_whitespace(header[static_cast<std::size_t>(j)]));

            int horizon_index = -1;

            if (is_survival_z_header(h, &horizon_index)) {
                z_indexed_cols.emplace_back(horizon_index, j);
            } else if (is_survival_w_header(h, &horizon_index)) {
                w_indexed_cols.emplace_back(horizon_index, j);
            } else if (h == "z") {
                if (scalar_z_col >= 0) {
                    throw std::runtime_error("CSV has multiple scalar z columns.");
                }
                scalar_z_col = j;
            } else if (is_weight_header(h)) {
                if (w_col >= 0) {
                    throw std::runtime_error("CSV has multiple global weight columns.");
                }
                w_col = j;
            } else if (is_x_header(h)) {
                x_cols.push_back(j);
            } else if (is_y_header(h)) {
                y_cols.push_back(j);
            } else if (is_r_header(h)) {
                r_cols.push_back(j);
            }
        }
    } else {
        for (int j = 0; j < width - 1; ++j) {
            x_cols.push_back(j);
        }
        y_cols.push_back(width - 1);
    }

    auto sort_and_validate_indexed = [](
        std::vector<std::pair<int, int>>* cols,
        const char* label) {

        std::sort(cols->begin(), cols->end());

        for (std::size_t j = 0; j < cols->size(); ++j) {
            if ((*cols)[j].first != static_cast<int>(j)) {
                throw std::runtime_error(
                    std::string(label) +
                    " horizon indices must be contiguous and start at 0.");
            }

            if (j > 0 && (*cols)[j - 1].first == (*cols)[j].first) {
                throw std::runtime_error(
                    std::string("Duplicate ") + label + " horizon index.");
            }
        }
    };

    sort_and_validate_indexed(&z_indexed_cols, "z");
    sort_and_validate_indexed(&w_indexed_cols, "w");

    const bool survival_curve_mode =
        !z_indexed_cols.empty() || !w_indexed_cols.empty();

    if (survival_curve_mode) {
        if (z_indexed_cols.empty()) {
            throw std::runtime_error(
                "Indexed multi-horizon weights require matching z0,z1,... columns.");
        }

        if (scalar_z_col >= 0 || !r_cols.empty()) {
            throw std::runtime_error(
                "Do not mix multi-horizon z* columns with scalar z or r* columns.");
        }

        if (w_col >= 0) {
            throw std::runtime_error(
                "Do not mix indexed w0,w1,... columns with a global weight column.");
        }

        if (!w_indexed_cols.empty() &&
            w_indexed_cols.size() != z_indexed_cols.size()) {
            throw std::runtime_error(
                "The number of indexed w* columns must equal the number of z* columns.");
        }
    } else if (scalar_z_col >= 0) {
        r_cols.push_back(scalar_z_col);
    }

    const bool spectral_mode = !r_cols.empty();

    if (survival_curve_mode && spectral_mode) {
        throw std::runtime_error(
            "CSV cannot contain both spectral r* and multi-horizon survival z* targets.");
    }

    int y_col = -1;

    if (survival_curve_mode) {
        y_col = choose_y_column(y_cols, -1);
    } else if (spectral_mode) {
        y_col = choose_y_column(y_cols, -1);
    } else {
        y_col = choose_y_column(y_cols, target_index);

        if (y_col < 0) {
            if (target_index >= 0) {
                throw std::runtime_error(
                    "target-index requires CSV headers with y* columns.");
            }
            y_col = width - 1;
        }
    }

    if (header_detected && x_cols.empty()) {
        std::vector<int> reserved = y_cols;
        reserved.insert(reserved.end(), r_cols.begin(), r_cols.end());

        if (scalar_z_col >= 0) reserved.push_back(scalar_z_col);
        for (const auto& v : z_indexed_cols) reserved.push_back(v.second);
        for (const auto& v : w_indexed_cols) reserved.push_back(v.second);
        if (w_col >= 0) reserved.push_back(w_col);

        for (int j = 0; j < width; ++j) {
            if (!contains_col(reserved, j)) {
                x_cols.push_back(j);
            }
        }
    }

    if (x_cols.empty()) {
        throw std::runtime_error(
            "No covariate columns found. Use x* headers or headerless CSV.");
    }

    dataset.n = static_cast<int>(rows.size());
    dataset.p = static_cast<int>(x_cols.size());
    dataset.num_horizons = survival_curve_mode
        ? static_cast<int>(z_indexed_cols.size())
        : 0;
    dataset.q = survival_curve_mode
        ? dataset.num_horizons
        : (spectral_mode ? static_cast<int>(r_cols.size()) : 1);
    dataset.legacy_scalar_target = !spectral_mode && !survival_curve_mode;

    if (dataset.q <= 0 || dataset.q > MAX_Q) {
        throw std::runtime_error(
            "Target dimension must satisfy 1 <= q <= MAX_Q.");
    }

    dataset.x.reserve(static_cast<std::size_t>(dataset.n * dataset.p));

    if (survival_curve_mode) {
        dataset.survival_z.reserve(
            static_cast<std::size_t>(dataset.n * dataset.num_horizons));
        dataset.survival_w.reserve(
            static_cast<std::size_t>(dataset.n * dataset.num_horizons));
        dataset.time_weights.assign(
            static_cast<std::size_t>(dataset.num_horizons),
            1.0);

        if (y_col >= 0) {
            dataset.y.reserve(static_cast<std::size_t>(dataset.n));
        }
    } else if (spectral_mode) {
        dataset.r.reserve(static_cast<std::size_t>(dataset.n * dataset.q));

        if (y_col >= 0) {
            dataset.y.reserve(static_cast<std::size_t>(dataset.n));
        }
    } else {
        dataset.y.reserve(static_cast<std::size_t>(dataset.n));
    }

    if (!survival_curve_mode && w_col >= 0) {
        dataset.w.reserve(static_cast<std::size_t>(dataset.n));
    }

    for (const std::vector<double>& row : rows) {
        for (int col : x_cols) {
            dataset.x.push_back(row[static_cast<std::size_t>(col)]);
        }

        if (survival_curve_mode) {
            for (int k = 0; k < dataset.num_horizons; ++k) {
                dataset.survival_z.push_back(
                    row[static_cast<std::size_t>(
                        z_indexed_cols[static_cast<std::size_t>(k)].second)]);

                const double wik = w_indexed_cols.empty()
                    ? 1.0
                    : row[static_cast<std::size_t>(
                          w_indexed_cols[static_cast<std::size_t>(k)].second)];

                dataset.survival_w.push_back(wik);
            }

            if (y_col >= 0) {
                dataset.y.push_back(row[static_cast<std::size_t>(y_col)]);
            }
        } else if (spectral_mode) {
            for (int col : r_cols) {
                dataset.r.push_back(row[static_cast<std::size_t>(col)]);
            }

            if (y_col >= 0) {
                dataset.y.push_back(row[static_cast<std::size_t>(y_col)]);
            }
        } else {
            dataset.y.push_back(row[static_cast<std::size_t>(y_col)]);
        }

        if (!survival_curve_mode && w_col >= 0) {
            dataset.w.push_back(row[static_cast<std::size_t>(w_col)]);
        }
    }

    finalize_dataset(&dataset);
    return dataset;
}

Dataset make_train_split(
    const Dataset& dataset,
    int seed,
    double train_ratio,
    int max_rows) {

    if (!(train_ratio > 0.0 && train_ratio < 1.0)) {
        throw std::runtime_error("train-ratio must be in (0,1).");
    }

    if (dataset.n <= 1) {
        throw std::runtime_error(
            "dataset must contain at least 2 rows to split.");
    }

    validate_base_dataset(dataset);

    std::vector<int> idx(static_cast<std::size_t>(dataset.n));

    for (int i = 0; i < dataset.n; ++i) {
        idx[static_cast<std::size_t>(i)] = i;
    }

    std::mt19937 rng(static_cast<std::mt19937::result_type>(seed));
    std::shuffle(idx.begin(), idx.end(), rng);

    int used = dataset.n;

    if (max_rows > 0 && max_rows < used) {
        used = max_rows;
    }

    idx.resize(static_cast<std::size_t>(used));

    int n_train =
        static_cast<int>(
            std::floor(train_ratio * static_cast<double>(used)));

    n_train = std::max(1, std::min(used - 1, n_train));
    idx.resize(static_cast<std::size_t>(n_train));

    Dataset out{};
    out.name = dataset.name + ":train";
    out.n = n_train;
    out.p = dataset.p;
    out.q = dataset.q;
    out.num_horizons = dataset.num_horizons;
    out.time_weights = dataset.time_weights;
    out.time_grid = dataset.time_grid;
    out.legacy_scalar_target = dataset.legacy_scalar_target;

    out.x.reserve(static_cast<std::size_t>(out.n * out.p));

    if (!dataset.y.empty()) {
        out.y.reserve(static_cast<std::size_t>(out.n));
    }

    if (!dataset.r.empty()) {
        out.r.reserve(static_cast<std::size_t>(out.n * out.q));
    }

    if (!dataset.w.empty()) {
        out.w.reserve(static_cast<std::size_t>(out.n));
    }

    if (!dataset.survival_z.empty()) {
        out.survival_z.reserve(
            static_cast<std::size_t>(out.n * out.num_horizons));
        out.survival_w.reserve(
            static_cast<std::size_t>(out.n * out.num_horizons));
    }

    for (int row : idx) {
        const std::size_t x_base =
            static_cast<std::size_t>(row * dataset.p);

        for (int j = 0; j < dataset.p; ++j) {
            out.x.push_back(
                dataset.x[x_base + static_cast<std::size_t>(j)]);
        }

        if (!dataset.y.empty()) {
            out.y.push_back(dataset.y[static_cast<std::size_t>(row)]);
        }

        if (!dataset.r.empty()) {
            const std::size_t r_base =
                static_cast<std::size_t>(row * dataset.q);

            for (int a = 0; a < dataset.q; ++a) {
                out.r.push_back(
                    dataset.r[r_base + static_cast<std::size_t>(a)]);
            }
        }

        if (!dataset.w.empty()) {
            out.w.push_back(dataset.w[static_cast<std::size_t>(row)]);
        }

        if (!dataset.survival_z.empty()) {
            const std::size_t base =
                static_cast<std::size_t>(row * dataset.num_horizons);

            for (int k = 0; k < dataset.num_horizons; ++k) {
                out.survival_z.push_back(
                    dataset.survival_z[base + static_cast<std::size_t>(k)]);
                out.survival_w.push_back(
                    dataset.survival_w[base + static_cast<std::size_t>(k)]);
            }
        }
    }

    finalize_dataset(&out);
    return out;
}

void print_result(
    const SolveResult& result,
    const std::string& label) {

    std::cout << label << '\n';
    std::cout << std::setprecision(15);

    std::cout << "  error=" << result.error << '\n';
    std::cout << "  objective=" << result.objective << '\n';
    std::cout << "  weighted_sse=" << result.weighted_sse << '\n';
    std::cout << "  penalty=" << result.penalty << '\n';
    std::cout << "  lambda_eff=" << result.lambda_eff << '\n';

    std::cout << "  depth=" << result.depth << '\n';
    std::cout << "  q=" << result.q << '\n';
    if (result.num_horizons > 0) {
        std::cout << "  num_horizons=" << result.num_horizons << '\n';
    }
    std::cout << "  num_splits=" << result.num_splits << '\n';
    std::cout << "  num_leaves=" << result.num_leaves << '\n';

    std::cout << "  mode=" << result.mode << '\n';
    std::cout << "  objective_mode=" << result.objective_mode << '\n';
    std::cout << "  objective_name="
              << (result.survival_mode && result.q == 1
                      ? "survival_ipcw_brier"
                      : result.objective_mode)
              << '\n';
    std::cout << "  core_objective="
              << (result.core_objective.empty()
                      ? (result.q == 1
                            ? "weighted_scalar_sse"
                            : "weighted_multioutput_sse")
                      : result.core_objective)
              << '\n';
    std::cout << "  backend=" << result.backend << '\n';

    std::cout << "  global_optimality_certified="
              << (result.global_optimality_certified ? "true" : "false")
              << '\n';

    print_split_line(
        "root",
        result.config.root_feature,
        result.config.root_threshold);

    print_split_line(
        "left_child",
        result.config.left_feature,
        result.config.left_threshold);

    print_split_line(
        "right_child",
        result.config.right_feature,
        result.config.right_threshold);

    print_split_line(
        "LL",
        result.config.ll_feature,
        result.config.ll_threshold);

    print_split_line(
        "LR",
        result.config.lr_feature,
        result.config.lr_threshold);

    print_split_line(
        "RL",
        result.config.rl_feature,
        result.config.rl_threshold);

    print_split_line(
        "RR",
        result.config.rr_feature,
        result.config.rr_threshold);

    if (!result.config.heap_feature.empty()) {
        print_vector_int("heap_features", result.config.heap_feature);
    }

    if (!result.config.heap_threshold.empty()) {
        print_vector_double("heap_thresholds", result.config.heap_threshold);
    }

    std::cout << "  pred_LL=" << result.config.pred_LL << '\n';
    std::cout << "  pred_LR=" << result.config.pred_LR << '\n';
    std::cout << "  pred_RL=" << result.config.pred_RL << '\n';
    std::cout << "  pred_RR=" << result.config.pred_RR << '\n';

    if (!result.leaf_ids.empty()) {
        print_vector_int("leaf_ids", result.leaf_ids);
    }

    if (!result.leaf_counts.empty()) {
        print_vector_int("leaf_counts", result.leaf_counts);
    }

    if (!result.leaf_masses.empty()) {
        print_vector_double("leaf_masses", result.leaf_masses);

        if (result.survival_mode && result.num_horizons == 0) {
            print_vector_double("leaf_effective_weights", result.leaf_masses);
        }
    }

    if (result.survival_mode) {
        std::cout << "  survival_mode=true\n";

        if (result.num_horizons > 0) {
            std::cout << "  integrated_ipcw_objective="
                      << result.objective << '\n';
            std::cout << "  integrated_ipcw_brier_loss="
                      << result.weighted_sse << '\n';
        } else {
            if (std::isfinite(result.tau)) {
                std::cout << "  tau=" << result.tau << '\n';
            }
            std::cout << "  ipcw_objective=" << result.objective << '\n';
            std::cout << "  ipcw_weighted_sse=" << result.weighted_sse << '\n';
            if (result.weight_sum > 0.0) {
                std::cout << "  ipcw_brier_mean="
                          << (result.weighted_sse / result.weight_sum)
                          << '\n';
            }
        }
    }

    if (result.original_n > 0) {
        std::cout << "  original_n=" << result.original_n << '\n';
        std::cout << "  n_positive_weight=" << result.n_positive_weight << '\n';
        std::cout << "  n_zero_weight_dropped="
                  << result.n_zero_weight_dropped << '\n';
        std::cout << "  weight_sum=" << result.weight_sum << '\n';
        std::cout << "  weight_max=" << result.weight_max << '\n';
    }

    if (result.num_horizons > 0) {
        if (!result.time_grid.empty()) {
            print_vector_double("time_grid", result.time_grid);
        }
        if (!result.time_weights.empty()) {
            print_vector_double("time_weights", result.time_weights);
        }
        if (!result.leaf_horizon_weights.empty()) {
            print_vector_double(
                "leaf_horizon_weights",
                result.leaf_horizon_weights);
        }
        if (!result.leaf_survival_curves.empty()) {
            std::cout << "  leaf_survival_curves=";
            const int K = result.num_horizons;
            const int leaves = static_cast<int>(
                result.leaf_survival_curves.size()) / K;

            for (int leaf = 0; leaf < leaves; ++leaf) {
                if (leaf > 0) std::cout << ';';
                std::cout << '[';

                for (int k = 0; k < K; ++k) {
                    if (k > 0) std::cout << ',';
                    std::cout << result.leaf_survival_curves[
                        static_cast<std::size_t>(leaf * K + k)];
                }

                std::cout << ']';
            }

            std::cout << '\n';
        }
    }

    if (!result.leaf_centroids.empty() && result.num_horizons == 0) {
        if (result.survival_mode && result.q == 1) {
            std::cout << "  leaf_survival_probabilities=";
        } else {
            std::cout << "  leaf_centroids=";
        }

        const int q = std::max(1, result.q);
        const int n_leaves =
            static_cast<int>(result.leaf_centroids.size()) / q;

        for (int leaf = 0; leaf < n_leaves; ++leaf) {
            if (leaf > 0) {
                std::cout << ';';
            }

            std::cout << '[';

            for (int a = 0; a < q; ++a) {
                if (a > 0) {
                    std::cout << ',';
                }

                const std::size_t idx =
                    static_cast<std::size_t>(leaf * q + a);

                std::cout << result.leaf_centroids[idx];
            }

            std::cout << ']';
        }

        std::cout << '\n';
    }

    if (result.runtime_ms > 0.0 ||
        result.preprocessing_ms > 0.0 ||
        result.gpu_solve_ms > 0.0 ||
        result.postprocess_ms > 0.0) {

        std::cout << "  runtime_ms=" << result.runtime_ms << '\n';
        std::cout << "  preprocessing_ms=" << result.preprocessing_ms << '\n';
        std::cout << "  gpu_solve_ms=" << result.gpu_solve_ms << '\n';
        std::cout << "  postprocess_ms=" << result.postprocess_ms << '\n';
    }

    if (result.gpu_memory_bytes > 0) {
        std::cout << "  gpu_memory_bytes="
                  << result.gpu_memory_bytes
                  << '\n';
    }
}

}

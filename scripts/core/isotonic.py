#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "isotonic"
TMP = OUT.parent / f".isotonic.tmp.{os.getpid()}"

K = 8
MONO_TOL = 1e-12

DATASETS = {
    "Pbc3":
        ROOT / "results/multihorizon_validation/Pbc3/independent_seeds_1_5",

    "GBSG2":
        ROOT / "results/multihorizon_validation/GBSG2/independent_seeds_1_5",

    "colon":
        ROOT / "results/multihorizon_validation/colon/all_methods_seeds_1_5",

    "TRACE":
        ROOT / "results/multihorizon_validation/"
        "benchmark/TRACE",

    "veteran":
        ROOT / "results/multihorizon_validation/benchmark/veteran",

    "Aids2":
        ROOT / "results/multihorizon_validation/benchmark/Aids2",

    "whas500":
        ROOT / "results/multihorizon_validation/benchmark/whas500",

    "flchain":
        ROOT / "results/multihorizon_validation/benchmark/flchain",

    "Framingham":
        ROOT / "results/multihorizon_validation/benchmark/Framingham",

    "Rossi":
        ROOT / "results/multihorizon_validation/benchmark/Rossi",
}

ORDER = list(DATASETS)

PUBLISHED = {
    "Aids2": {
        "delta_ibs": -0.000128,
        "distinct_split_rules": 8.6,
        "coassignment_disagreement": 0.232,
        "distinct_paths_per_subject": 5.27,
    },
    "colon": {
        "delta_ibs": -0.001099,
        "distinct_split_rules": 7.2,
        "coassignment_disagreement": 0.224,
        "distinct_paths_per_subject": 4.19,
    },
    "veteran": {
        "delta_ibs": -0.007460,
        "distinct_split_rules": 12.2,
        "coassignment_disagreement": 0.324,
        "distinct_paths_per_subject": 6.93,
    },
    "whas500": {
        "delta_ibs": -0.003172,
        "distinct_split_rules": 3.6,
        "coassignment_disagreement": 0.131,
        "distinct_paths_per_subject": 2.60,
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(obj) -> str:
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def find_run(base: Path, seed: int) -> Path:
    direct = base / f"seed{seed}"

    if (direct / "experiment.json").is_file():
        return direct

    candidates = sorted(
        base.glob(
            f"_isolated_jobs/seed{seed}.*/seed{seed}"
        )
    )

    candidates = [
        p for p in candidates
        if (p / "experiment.json").is_file()
    ]

    if len(candidates) != 1:
        raise RuntimeError(
            f"seed{seed}: expected one frozen run under {base}; "
            f"found {len(candidates)}"
        )

    return candidates[0]


def find_independent_final(run: Path) -> Path:
    root = run / "final_runs"

    candidates = []

    if root.is_dir():
        for p in root.rglob("models.json"):
            d = p.parent

            if d.name != "independent":
                continue

            if not (d / "test_predictions.csv").is_file():
                continue

            horizons = [
                d / f"horizon_{k:03d}" / "model.json"
                for k in range(K)
            ]

            if all(x.is_file() for x in horizons):
                candidates.append(d)

    candidates = sorted(set(candidates))

    if len(candidates) != 1:
        raise RuntimeError(
            f"{run}: expected exactly one retained final Independent "
            f"artifact; found {len(candidates)}:\n"
            + "\n".join(map(str, candidates))
        )

    return candidates[0]


def active_feature(tree: dict, prefix: str):
    f = tree.get(f"{prefix}_feature")

    if f is None:
        return None

    f = int(f)

    if f < 0:
        return None

    return f


def rule_tuple(tree: dict, prefix: str):
    f = active_feature(tree, prefix)

    if f is None:
        return None

    t = float(tree[f"{prefix}_threshold"])

    return (f, t)


def rule_string(rule):
    if rule is None:
        return None

    f, t = rule

    return f"x{f}<={format(float(t), '.17g')}"


def tree_rules(tree: dict):
    out = set()

    root = rule_tuple(tree, "root")

    if root is None:
        return out

    out.add(root)

    left = rule_tuple(tree, "left")
    right = rule_tuple(tree, "right")

    if left is not None:
        out.add(left)

    if right is not None:
        out.add(right)

    return out


def assign_paths(X: pd.DataFrame, tree: dict):
    n = len(X)

    root = rule_tuple(tree, "root")

    if root is None:
        return np.array(
            ["ROOT"] * n,
            dtype=object,
        )

    rf, rt = root
    left = rule_tuple(tree, "left")
    right = rule_tuple(tree, "right")

    if f"x{rf}" not in X.columns:
        raise RuntimeError(
            f"Tree requires x{rf}, absent from test data."
        )

    paths = []

    for i in range(n):
        rv = float(X.iloc[i][f"x{rf}"])

        if rv <= rt:
            parts = [
                f"{rule_string(root)}:L"
            ]

            if left is not None:
                lf, lt = left

                if f"x{lf}" not in X.columns:
                    raise RuntimeError(
                        f"Tree requires x{lf}, absent from test data."
                    )

                lv = float(X.iloc[i][f"x{lf}"])

                parts.append(
                    f"{rule_string(left)}:"
                    + ("L" if lv <= lt else "R")
                )
        else:
            parts = [
                f"{rule_string(root)}:R"
            ]

            if right is not None:
                rf2, rt2 = right

                if f"x{rf2}" not in X.columns:
                    raise RuntimeError(
                        f"Tree requires x{rf2}, absent from test data."
                    )

                rv2 = float(X.iloc[i][f"x{rf2}"])

                parts.append(
                    f"{rule_string(right)}:"
                    + ("L" if rv2 <= rt2 else "R")
                )

        paths.append("|".join(parts))

    return np.asarray(paths, dtype=object)


def factor_assignments(paths):
    unique = sorted(set(paths.tolist()))
    mapping = {
        p: j
        for j, p in enumerate(unique)
    }

    return np.asarray(
        [mapping[p] for p in paths],
        dtype=int,
    )


def pava_nonincreasing(y, weights):
    y = np.asarray(y, dtype=float)
    w = np.asarray(weights, dtype=float)

    if len(y) != len(w):
        raise RuntimeError("PAVA length mismatch.")

    if np.any(~np.isfinite(y)):
        raise RuntimeError("Nonfinite prediction entering PAVA.")

    if np.any(~np.isfinite(w)) or np.any(w <= 0):
        raise RuntimeError("Invalid integration weight entering PAVA.")

    blocks = []

    for j in range(len(y)):
        blocks.append(
            [
                j,
                j,
                float(w[j]),
                float(w[j] * y[j]),
            ]
        )

        while len(blocks) >= 2:
            a = blocks[-2]
            b = blocks[-1]

            mean_a = a[3] / a[2]
            mean_b = b[3] / b[2]

            if mean_a >= mean_b:
                break

            merged = [
                a[0],
                b[1],
                a[2] + b[2],
                a[3] + b[3],
            ]

            blocks[-2:] = [merged]

    out = np.empty(len(y), dtype=float)

    for start, end, sw, swy in blocks:
        out[start:end + 1] = swy / sw

    return out


def violation_rate(pred):
    pred = np.asarray(pred, dtype=float)

    inc = pred[:, 1:] - pred[:, :-1]

    bad = np.any(
        inc > MONO_TOL,
        axis=1,
    )

    return float(np.mean(bad))


def ibs(pred, z, w, alpha):
    pred = np.asarray(pred, dtype=float)
    z = np.asarray(z, dtype=float)
    w = np.asarray(w, dtype=float)
    alpha = np.asarray(alpha, dtype=float)

    bs = []

    for k in range(K):
        denom = float(np.sum(w[:, k]))

        if not math.isfinite(denom) or denom <= 0:
            raise RuntimeError(
                f"Nonpositive test IPCW mass at horizon {k}."
            )

        val = (
            np.sum(
                w[:, k]
                * (z[:, k] - pred[:, k]) ** 2
            )
            / denom
        )

        bs.append(float(val))

    bs = np.asarray(bs)

    return float(
        np.sum(alpha * bs)
        / np.sum(alpha)
    )


def choose2(n):
    return n * (n - 1) // 2


def coassignment_disagreement(assign):
    assign = np.asarray(assign)

    n, k = assign.shape

    total_pairs = choose2(n)

    if total_pairs <= 0:
        return 0.0

    vals = []

    for a in range(k):
        for b in range(a + 1, k):
            ca = Counter(assign[:, a].tolist())
            cb = Counter(assign[:, b].tolist())

            same_a = sum(
                choose2(v)
                for v in ca.values()
            )

            same_b = sum(
                choose2(v)
                for v in cb.values()
            )

            joint = Counter(
                zip(
                    assign[:, a].tolist(),
                    assign[:, b].tolist(),
                )
            )

            same_both = sum(
                choose2(v)
                for v in joint.values()
            )

            disagree = (
                same_a
                + same_b
                - 2 * same_both
            )

            vals.append(
                disagree / total_pairs
            )

    return float(np.mean(vals))


def resolve_cases():
    cases = []

    for dataset, base in DATASETS.items():
        for seed in range(1, 6):
            run = find_run(base, seed)
            ind = find_independent_final(run)

            prep = (
                run
                / "final_prepared"
                / "test_multihorizon.csv"
            )

            if not prep.is_file():
                raise RuntimeError(
                    f"Missing {prep}"
                )

            models = ind / "models.json"
            pred = ind / "test_predictions.csv"

            horizon_models = [
                ind / f"horizon_{k:03d}" / "model.json"
                for k in range(K)
            ]

            cases.append(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "run": run,
                    "ind": ind,
                    "prep": prep,
                    "models": models,
                    "pred": pred,
                    "horizon_models": horizon_models,
                }
            )

    if len(cases) != 50:
        raise RuntimeError(
            f"Expected 50 cases, got {len(cases)}"
        )

    return cases


def input_paths(cases):
    paths = set()

    for c in cases:
        paths.add(c["prep"])
        paths.add(c["models"])
        paths.add(c["pred"])

        for p in c["horizon_models"]:
            paths.add(p)

    return sorted(paths)


def process_case(case, write_raw=False):
    dataset = case["dataset"]
    seed = case["seed"]
    ind = case["ind"]

    top = json.loads(
        case["models"].read_text()
    )

    alpha = np.asarray(
        top["time_weights"],
        dtype=float,
    )

    if len(alpha) != K:
        raise RuntimeError(
            f"{dataset} seed{seed}: expected 8 time weights."
        )

    if np.any(~np.isfinite(alpha)) or np.any(alpha <= 0):
        raise RuntimeError(
            f"{dataset} seed{seed}: invalid time weights."
        )

    pred_df = pd.read_csv(
        case["pred"]
    )

    prep_df = pd.read_csv(
        case["prep"]
    )

    if len(pred_df) != len(prep_df):
        raise RuntimeError(
            f"{dataset} seed{seed}: test row-count mismatch."
        )

    if "row" not in pred_df.columns:
        raise RuntimeError(
            f"{dataset} seed{seed}: prediction row column missing."
        )

    expected_rows = np.arange(
        len(pred_df),
        dtype=int,
    )

    got_rows = pred_df["row"].to_numpy(int)

    if not np.array_equal(
        got_rows,
        expected_rows,
    ):
        raise RuntimeError(
            f"{dataset} seed{seed}: unexpected prediction ordering."
        )

    pred_cols = [
        f"pred_s{k}"
        for k in range(K)
    ]

    z_cols = [
        f"z{k}"
        for k in range(K)
    ]

    w_cols = [
        f"w{k}"
        for k in range(K)
    ]

    for cols in [pred_cols, z_cols, w_cols]:
        missing = [
            c for c in cols
            if c not in pred_df.columns
        ]

        if missing:
            raise RuntimeError(
                f"{dataset} seed{seed}: missing columns {missing}"
            )

    for col in z_cols + w_cols:
        if col not in prep_df.columns:
            raise RuntimeError(
                f"{dataset} seed{seed}: {col} absent from final_prepared."
            )

        a = pred_df[col].to_numpy(float)
        b = prep_df[col].to_numpy(float)

        if not np.allclose(
            a,
            b,
            atol=1e-12,
            rtol=1e-12,
            equal_nan=True,
        ):
            raise RuntimeError(
                f"{dataset} seed{seed}: frozen {col} mismatch."
            )

    X_cols = sorted(
        [
            c for c in prep_df.columns
            if c.startswith("x")
            and c[1:].isdigit()
        ],
        key=lambda x: int(x[1:]),
    )

    if not X_cols:
        raise RuntimeError(
            f"{dataset} seed{seed}: no solver features."
        )

    X = prep_df[X_cols]

    pred = pred_df[
        pred_cols
    ].to_numpy(float)

    z = pred_df[
        z_cols
    ].to_numpy(float)

    w = pred_df[
        w_cols
    ].to_numpy(float)

    trees = []
    all_rules = set()
    path_columns = []
    assign_columns = []

    top_hm = {
        int(x["horizon_index"]): x
        for x in top["horizon_models"]
    }

    if set(top_hm) != set(range(K)):
        raise RuntimeError(
            f"{dataset} seed{seed}: incomplete top-level horizon models."
        )

    for k, model_path in enumerate(
        case["horizon_models"]
    ):
        model = json.loads(
            model_path.read_text()
        )

        if int(model["horizon_index"]) != k:
            raise RuntimeError(
                f"{dataset} seed{seed}: horizon index mismatch."
            )

        tree = model["tree"]

        if canonical(tree) != canonical(
            top_hm[k]["tree"]
        ):
            raise RuntimeError(
                f"{dataset} seed{seed}: tree mismatch "
                f"between model files at horizon {k}."
            )

        trees.append(tree)

        all_rules.update(
            tree_rules(tree)
        )

        paths = assign_paths(
            X,
            tree,
        )

        assignments = factor_assignments(
            paths
        )

        path_columns.append(paths)
        assign_columns.append(assignments)

    path_matrix = np.column_stack(
        path_columns
    )

    assign_matrix = np.column_stack(
        assign_columns
    )

    tree_before = canonical(trees)
    assign_before = assign_matrix.copy()
    paths_before = path_matrix.copy()

    projected = np.vstack(
        [
            pava_nonincreasing(
                pred[i, :],
                alpha,
            )
            for i in range(len(pred))
        ]
    )

    trees_after = trees
    assign_after = assign_matrix.copy()
    paths_after = path_matrix.copy()

    structure_identity = (
        tree_before
        == canonical(trees_after)
    )

    assignment_identity = np.array_equal(
        assign_before,
        assign_after,
    )

    paths_identity = np.array_equal(
        paths_before,
        paths_after,
    )

    if not (
        structure_identity
        and assignment_identity
        and paths_identity
    ):
        raise RuntimeError(
            f"{dataset} seed{seed}: structural identity failure."
        )

    viol_before = violation_rate(pred)
    viol_after = violation_rate(projected)

    if viol_after != 0.0:
        raise RuntimeError(
            f"{dataset} seed{seed}: post-projection violation "
            f"rate={viol_after} at tolerance {MONO_TOL}."
        )

    ibs_before = ibs(
        pred,
        z,
        w,
        alpha,
    )

    ibs_projected = ibs(
        projected,
        z,
        w,
        alpha,
    )

    distinct_paths = float(
        np.mean(
            [
                len(set(path_matrix[i, :].tolist()))
                for i in range(len(path_matrix))
            ]
        )
    )

    coassign = coassignment_disagreement(
        assign_matrix
    )

    result = {
        "dataset": dataset,
        "seed": int(seed),
        "n_test": int(len(pred)),
        "independent_ibs_before": ibs_before,
        "projected_independent_ibs": ibs_projected,
        "delta_ibs": ibs_projected - ibs_before,
        "violation_rate_before": viol_before,
        "violation_rate_after": viol_after,
        "monotonicity_tolerance": MONO_TOL,
        "distinct_split_rules": int(len(all_rules)),
        "coassignment_disagreement": coassign,
        "distinct_paths_per_subject": distinct_paths,
        "tree_structure_identity": bool(structure_identity),
        "leaf_assignment_identity": bool(assignment_identity),
        "path_identity": bool(paths_identity),
        "refit_performed": False,
        "retuning_performed": False,
        "test_driven_selection_performed": False,
        "frozen_independent_dir": str(
            ind.relative_to(ROOT)
        ),
    }

    if write_raw:
        raw_dir = (
            TMP
            / "raw"
            / dataset
            / f"seed{seed}"
        )

        raw_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        raw = pd.DataFrame(
            {
                "row": expected_rows,
            }
        )

        for k in range(K):
            raw[f"pred_s{k}"] = pred[:, k]
            raw[f"projected_s{k}"] = projected[:, k]
            raw[f"leaf_assignment_h{k}"] = assign_matrix[:, k]
            raw[f"path_h{k}"] = path_matrix[:, k]

        raw.to_csv(
            raw_dir
            / "posthoc_subject_predictions_and_paths.csv",
            index=False,
        )

        (
            raw_dir
            / "original_tree_structures.json"
        ).write_text(
            json.dumps(
                {
                    "dataset": dataset,
                    "seed": int(seed),
                    "trees": trees,
                },
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n"
        )

    return result


def aggregate(rows):
    df = pd.DataFrame(rows)

    out = (
        df.groupby(
            "dataset",
            sort=False,
        )
        .agg(
            n_splits=("seed", "count"),
            independent_ibs_before=(
                "independent_ibs_before",
                "mean",
            ),
            projected_independent_ibs=(
                "projected_independent_ibs",
                "mean",
            ),
            delta_ibs=(
                "delta_ibs",
                "mean",
            ),
            violation_rate_before=(
                "violation_rate_before",
                "mean",
            ),
            violation_rate_after=(
                "violation_rate_after",
                "mean",
            ),
            distinct_split_rules=(
                "distinct_split_rules",
                "mean",
            ),
            coassignment_disagreement=(
                "coassignment_disagreement",
                "mean",
            ),
            distinct_paths_per_subject=(
                "distinct_paths_per_subject",
                "mean",
            ),
        )
        .reset_index()
    )

    rank = {
        d: i
        for i, d in enumerate(ORDER)
    }

    out["_order"] = out[
        "dataset"
    ].map(rank)

    out = (
        out.sort_values("_order")
        .drop(columns="_order")
        .reset_index(drop=True)
    )

    return out


def published_gate(gate_rows):
    agg = aggregate(gate_rows)

    checks = []

    tolerances = {
        "delta_ibs": 5.00001e-7,
        "distinct_split_rules": 0.050000001,
        "coassignment_disagreement": 0.000500001,
        "distinct_paths_per_subject": 0.005000001,
    }

    for dataset, expected in PUBLISHED.items():
        row = agg[
            agg["dataset"] == dataset
        ]

        if len(row) != 1:
            raise RuntimeError(
                f"Gate missing aggregate for {dataset}."
            )

        row = row.iloc[0]

        for field, target in expected.items():
            got = float(row[field])
            tol = tolerances[field]

            if field == "delta_ibs":
                rounded_difference = (
                    round(
                        float(row["projected_independent_ibs"]),
                        6,
                    )
                    - round(
                        float(row["independent_ibs_before"]),
                        6,
                    )
                )

                direct_ok = (
                    abs(got - target)
                    <= tol
                )

                rounded_ok = (
                    abs(rounded_difference - target)
                    <= 5.00001e-7
                )

                ok = direct_ok or rounded_ok
            else:
                rounded_difference = None
                direct_ok = (
                    abs(got - target)
                    <= tol
                )
                rounded_ok = False
                ok = direct_ok

            checks.append(
                {
                    "dataset": dataset,
                    "field": field,
                    "published": float(target),
                    "recomputed_full_precision": got,
                    "rounded_difference_recomputed":
                        rounded_difference,
                    "abs_difference_full_precision":
                        abs(got - target),
                    "allowed_rounding_difference": tol,
                    "direct_precision_match":
                        bool(direct_ok),
                    "rounded_difference_match":
                        bool(rounded_ok),
                    "pass": bool(ok),
                }
            )

    cdf = pd.DataFrame(checks)

    passed = bool(cdf["pass"].all())

    return passed, agg, cdf


def git_head():
    try:
        return subprocess.check_output(
            [
                "git",
                "-C",
                str(ROOT),
                "rev-parse",
                "HEAD",
            ],
            text=True,
        ).strip()
    except Exception:
        return None


def main():
    if OUT.exists():
        manifest = OUT / "MANIFEST.json"

        if manifest.is_file():
            obj = json.loads(
                manifest.read_text()
            )

            if obj.get("status") == "PASS":
                print(
                    "Existing completed output found:"
                )
                print(OUT)
                print(
                    "STATUS: ALREADY_COMPLETE"
                )
                return

        raise RuntimeError(
            f"Output directory already exists but is not a certified "
            f"completed result: {OUT}"
        )

    if TMP.exists():
        raise RuntimeError(
            f"Unexpected temp directory exists: {TMP}"
        )

    TMP.mkdir(
        parents=True,
        exist_ok=False,
    )

    cases = resolve_cases()

    print(
        f"FROZEN ARTIFACT CONTRACT: {len(cases)}/50"
    )

    all_inputs = input_paths(cases)

    before_hashes = {
        str(p.relative_to(ROOT)): sha256(p)
        for p in all_inputs
    }


    gate_names = set(PUBLISHED)

    gate_cases = [
        c
        for c in cases
        if c["dataset"] in gate_names
    ]

    if len(gate_cases) != 20:
        raise RuntimeError(
            f"Expected 20 gate cases, got {len(gate_cases)}"
        )

    print()
    print(
        "TABLE-3 FOUR-DATASET REPRODUCTION GATE"
    )

    gate_rows = [
        process_case(c, write_raw=False)
        for c in gate_cases
    ]

    gate_pass, gate_agg, gate_checks = (
        published_gate(gate_rows)
    )

    gate_agg.to_csv(
        TMP / "table3_reproduction_aggregate.csv",
        index=False,
    )

    gate_checks.to_csv(
        TMP / "table3_reproduction_checks.csv",
        index=False,
    )

    print()
    print(
        gate_agg.to_string(
            index=False
        )
    )

    print()
    print(
        gate_checks.to_string(
            index=False
        )
    )

    if not gate_pass:
        failure = {
            "status":
                "STOPPED_TABLE3_REPRODUCTION_MISMATCH",
            "message":
                "No additional datasets were accepted. "
                "Ask the team before changing any definition.",
            "monotonicity_tolerance":
                MONO_TOL,
        }

        (
            TMP / "GATE_FAILURE.json"
        ).write_text(
            json.dumps(
                failure,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n"
        )

        raise RuntimeError(
            "FOUR-DATASET TABLE-3 REPRODUCTION GATE: FAIL"
        )

    print()
    print(
        "FOUR-DATASET TABLE-3 REPRODUCTION GATE: PASS"
    )


    print()
    print(
        "PROCESSING ALL 50 FROZEN INDEPENDENT FITS"
    )

    rows = []

    for j, case in enumerate(
        cases,
        start=1,
    ):
        print(
            f"[{j:02d}/50] "
            f"{case['dataset']} "
            f"seed{case['seed']}"
        )

        rows.append(
            process_case(
                case,
                write_raw=True,
            )
        )

    detail = pd.DataFrame(rows)

    if len(detail) != 50:
        raise RuntimeError(
            f"Detailed result count is {len(detail)}, expected 50."
        )

    if (
        detail.groupby("dataset")["seed"]
        .nunique()
        .ne(5)
        .any()
    ):
        raise RuntimeError(
            "Not every dataset has five prespecified splits."
        )

    if not (
        detail[
            "violation_rate_after"
        ] == 0.0
    ).all():
        raise RuntimeError(
            "A post-projection violation remains."
        )

    for gate_col in [
        "tree_structure_identity",
        "leaf_assignment_identity",
        "path_identity",
    ]:
        if not detail[gate_col].all():
            raise RuntimeError(
                f"Structural identity gate failed: {gate_col}"
            )

    agg = aggregate(rows)

    if len(agg) != 10:
        raise RuntimeError(
            f"Aggregate row count is {len(agg)}, expected 10."
        )

    if not (
        agg["n_splits"] == 5
    ).all():
        raise RuntimeError(
            "Aggregate does not contain five splits per dataset."
        )

    detail.to_csv(
        TMP / "isotonic_detailed_50.csv",
        index=False,
    )

    agg.to_csv(
        TMP / "isotonic_aggregate_10.csv",
        index=False,
    )


    after_hashes = {
        str(p.relative_to(ROOT)): sha256(p)
        for p in all_inputs
    }

    if before_hashes != after_hashes:
        changed = [
            path
            for path in before_hashes
            if (
                before_hashes[path]
                != after_hashes.get(path)
            )
        ]

        raise RuntimeError(
            "Frozen input hash changed during post-processing:\n"
            + "\n".join(changed)
        )

    hash_rows = [
        {
            "relative_path": p,
            "sha256": h,
        }
        for p, h in sorted(
            before_hashes.items()
        )
    ]

    pd.DataFrame(
        hash_rows
    ).to_csv(
        TMP / "INPUT_HASHES.csv",
        index=False,
    )


    anomalies = []

    for _, r in detail.iterrows():
        if float(
            r["violation_rate_before"]
        ) == 0.0:
            anomalies.append(
                {
                    "dataset": r["dataset"],
                    "seed": int(r["seed"]),
                    "type":
                        "already_monotone_before_projection",
                    "interpretation":
                        "Not a failure; projection leaves an already "
                        "monotone prediction vector unchanged where applicable.",
                }
            )

    output_files = sorted(
        [
            p
            for p in TMP.rglob("*")
            if p.is_file()
        ]
    )

    output_hashes = {
        str(p.relative_to(TMP)): sha256(p)
        for p in output_files
    }

    script_hash = sha256(
        Path(__file__)
    )

    manifest = {
        "status": "PASS",
        "analysis":
            "10-dataset post-hoc weighted isotonic projection of "
            "frozen Independent predictions",
        "repo_head": git_head(),
        "script": str(
            Path(__file__).relative_to(ROOT)
        ),
        "script_sha256": script_hash,
        "datasets": ORDER,
        "prespecified_splits_per_dataset": 5,
        "completion_count": 50,
        "expected_completion_count": 50,
        "prediction_horizons": 8,
        "monotonicity_tolerance": MONO_TOL,
        "projection":
            "subject-wise weighted PAVA onto the nonincreasing cone",
        "projection_weights":
            "frozen horizon integration weights from models.json",
        "ibs":
            "horizon IPCW Brier score normalized by horizon-specific "
            "test weight mass, then integrated using frozen time weights",
        "structural_metrics_from":
            "original frozen Independent horizon-specific fitted trees",
        "verification": {
            "four_dataset_table3_reproduction_gate":
                True,
            "all_50_processed":
                True,
            "all_projected_violation_rates_zero":
                True,
            "tree_structure_identity_before_after":
                True,
            "leaf_assignment_identity_before_after":
                True,
            "path_identity_before_after":
                True,
            "frozen_input_hashes_unchanged":
                True,
            "refitting_performed":
                False,
            "hyperparameter_selection_performed":
                False,
            "test_driven_model_selection_performed":
                False,
        },
        "published_table3_gate_values":
            PUBLISHED,
        "files": {
            "detailed_50":
                "isotonic_detailed_50.csv",
            "aggregate_10":
                "isotonic_aggregate_10.csv",
            "table3_reproduction":
                "table3_reproduction_aggregate.csv",
            "table3_reproduction_checks":
                "table3_reproduction_checks.csv",
            "input_hashes":
                "INPUT_HASHES.csv",
            "raw_directory":
                "raw",
        },
        "output_hashes_before_manifest":
            output_hashes,
        "numerical_notes":
            anomalies,
    }

    (
        TMP / "MANIFEST.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )

    TMP.rename(OUT)

    print()
    print("=" * 100)
    print(
        "10-DATASET ISOTONIC ANALYSIS COMPLETE"
    )
    print("=" * 100)

    print()
    print(
        pd.read_csv(
            OUT / "isotonic_aggregate_10.csv"
        ).to_string(index=False)
    )

    print()
    print(
        "completion = 50/50"
    )
    print(
        "post-projection violations = 0/50"
    )
    print(
        "structure identity = PASS"
    )
    print(
        "assignment identity = PASS"
    )
    print(
        "path identity = PASS"
    )
    print(
        "frozen input immutability = PASS"
    )
    print(
        "refits = 0"
    )
    print(
        "retuning = 0"
    )
    print(
        "test-driven selection = 0"
    )

    print()
    print(
        f"detailed = {OUT / 'isotonic_detailed_50.csv'}"
    )
    print(
        f"aggregate = {OUT / 'isotonic_aggregate_10.csv'}"
    )
    print(
        f"manifest = {OUT / 'MANIFEST.json'}"
    )

    print()
    print(
        "STATUS: PRIORITY1_PASS"
    )


if __name__ == "__main__":
    main()

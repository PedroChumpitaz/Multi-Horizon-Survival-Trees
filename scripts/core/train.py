#!/usr/bin/env python3
"""Run the M1--M3 experiments.

M1: independent fixed-horizon trees.
M2: one shared tree with unconstrained leaf vectors.
M3: one shared tree with monotone PAVA leaf curves.

The C++ solver is used only for training. Test predictions are obtained by
routing test covariates through the trained tree(s) in Python and reusing the
leaf predictions estimated on the training data. The test set is never
re-optimized.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from common import (
    Depth2Tree,
    apply_leaf_curve_map,
    evaluate_prediction_frame,
    extract_leaf_curve_map,
    finite_or_none,
    indexed_columns,
    make_prediction_frame,
    parse_float_list,
    parse_solver_output,
    parse_str_list,
    read_json,
    write_json,
)


METHOD_ALIASES = {
    "m1": "independent",
    "independent": "independent",
    "m2": "shared-unconstrained",
    "shared-unconstrained": "shared-unconstrained",
    "unconstrained": "shared-unconstrained",
    "m3": "shared-monotone",
    "shared-monotone": "shared-monotone",
    "monotone": "shared-monotone",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared-dir", required=True, type=Path)
    parser.add_argument("--solver", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--backend", choices=("cpu-reference", "cuda"), default="cuda")
    parser.add_argument("--lambda-values", default="0,0.001,0.01,0.1")
    parser.add_argument(
        "--methods",
        default="independent,shared-unconstrained,shared-monotone",
    )
    parser.add_argument("--min-samples-leaf", type=int, default=1)
    parser.add_argument("--min-weight-leaf", type=float, default=0.0)
    parser.add_argument("--timeout-seconds", type=float, default=3600.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser


def normalize_methods(raw: str) -> List[str]:
    methods: List[str] = []
    for token in parse_str_list(raw):
        key = token.lower()
        if key not in METHOD_ALIASES:
            raise ValueError(f"Unknown method {token!r}.")
        method = METHOD_ALIASES[key]
        if method not in methods:
            methods.append(method)
    if not methods:
        raise ValueError("At least one method is required.")
    return methods


def lambda_slug(value: float) -> str:
    text = f"{value:.12g}"
    return text.replace("-", "m").replace("+", "").replace(".", "p")


def run_solver(command: Sequence[str], log_path: Path, timeout_seconds: float, verbose: bool) -> Dict[str, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    completed = subprocess.run(
        list(command),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout_seconds,
        check=False,
    )
    elapsed_ms = 1000.0 * (time.perf_counter() - start)
    log_path.write_text(completed.stdout, encoding="utf-8")
    if verbose:
        print("$ " + " ".join(command))
        print(completed.stdout)
    if completed.returncode != 0:
        raise RuntimeError(
            f"Solver failed with exit code {completed.returncode}. See {log_path}."
        )
    fields = parse_solver_output(completed.stdout)
    if "objective" not in fields:
        raise RuntimeError(f"Could not parse solver objective from {log_path}.")
    fields["wall_clock_ms"] = elapsed_ms
    return fields


def feature_matrix(frame: pd.DataFrame, feature_cols: Sequence[str]) -> np.ndarray:
    missing = [column for column in feature_cols if column not in frame.columns]
    if missing:
        raise ValueError(f"Prepared data are missing feature columns: {missing}")
    matrix = frame[list(feature_cols)].to_numpy(dtype=float)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Prepared feature matrix contains non-finite values.")
    return matrix


def model_payload(tree: Depth2Tree, fields: Mapping[str, Any], leaf_map: Mapping[int, np.ndarray]) -> Dict[str, Any]:
    selected = {
        key: finite_or_none(fields.get(key))
        for key in (
            "objective",
            "weighted_sse",
            "penalty",
            "lambda_eff",
            "num_splits",
            "num_leaves",
            "runtime_ms",
            "gpu_memory_bytes",
            "wall_clock_ms",
            "global_optimality_certified",
            "num_evaluated_roots",
            "num_evaluated_subtrees",
        )
        if key in fields
    }
    return {
        "tree": tree.to_dict(),
        "solver_result": selected,
        "leaf_curves": {
            str(leaf): [float(value) for value in curve]
            for leaf, curve in sorted(leaf_map.items())
        },
    }


def consistency_check(
    parsed_loss: float,
    evaluated_loss: float,
    label: str,
    tolerance: float = 1e-7,
) -> float:
    difference = abs(parsed_loss - evaluated_loss)
    scale = 1.0 + abs(parsed_loss) + abs(evaluated_loss)
    if difference > tolerance * scale:
        raise RuntimeError(
            f"{label}: solver training loss {parsed_loss:.17g} differs from "
            f"recomputed loss {evaluated_loss:.17g} (difference {difference:.3g})."
        )
    return difference


def run_shared(
    method: str,
    solver: Path,
    train: pd.DataFrame,
    test: pd.DataFrame,
    train_source_path: Path,
    feature_cols: Sequence[str],
    time_grid: Sequence[float],
    alpha: Sequence[float],
    lambda_value: float,
    run_dir: Path,
    depth: int,
    backend: str,
    min_samples_leaf: int,
    min_weight_leaf: float,
    timeout_seconds: float,
    verbose: bool,
) -> Dict[str, Any]:
    objective = {
        "shared-unconstrained": "survival-multihorizon-unconstrained",
        "shared-monotone": "survival-multihorizon-monotone",
    }[method]
    train_csv = run_dir / "train_predictions.csv"
    log_path = run_dir / "solver.log"
    command = [
            str(solver),
            "--csv",
            str(train_source_path),
            "--depth",
            str(depth),
            "--objective",
            objective,
            "--backend",
            backend,
            "--lambda",
            f"{lambda_value:.17g}",
            "--min-samples-leaf",
            str(min_samples_leaf),
            "--min-weight-leaf",
            f"{min_weight_leaf:.17g}",
            "--time-grid",
            ",".join(f"{value:.17g}" for value in time_grid),
            "--time-weights",
            ",".join(f"{value:.17g}" for value in alpha),
            "--write-survival-curves",
            str(train_csv),
        ]
    fields = run_solver(command, log_path, timeout_seconds, verbose)
    tree = Depth2Tree.from_solver_fields(fields)
    leaf_map = extract_leaf_curve_map(train_csv, expected_k=len(time_grid))

    train_x = feature_matrix(train, feature_cols)
    test_x = feature_matrix(test, feature_cols)
    train_leaf = tree.route(train_x)
    test_leaf = tree.route(test_x)
    train_pred = apply_leaf_curve_map(train_leaf, leaf_map, len(time_grid))
    test_pred = apply_leaf_curve_map(test_leaf, leaf_map, len(time_grid))

    train_frame = make_prediction_frame(train, train_leaf, train_pred)
    test_frame = make_prediction_frame(test, test_leaf, test_pred)
    train_frame.to_csv(train_csv, index=False)
    test_csv = run_dir / "test_predictions.csv"
    test_frame.to_csv(test_csv, index=False)

    train_metrics = evaluate_prediction_frame(train_frame, alpha)
    test_metrics = evaluate_prediction_frame(test_frame, alpha)
    parsed_weighted_sse = float(fields["weighted_sse"])
    loss_difference = consistency_check(
        parsed_weighted_sse,
        float(train_metrics["raw_integrated_weighted_brier_loss"]),
        method,
    )

    model = model_payload(tree, fields, leaf_map)
    model["method"] = method
    model["objective_cli"] = objective
    model["lambda"] = lambda_value
    model["time_grid"] = list(map(float, time_grid))
    model["time_weights"] = list(map(float, alpha))
    model["training_loss_recomputation_abs_diff"] = loss_difference
    write_json(run_dir / "model.json", model)

    metrics = {
        "method": method,
        "lambda": lambda_value,
        "train": train_metrics,
        "test": test_metrics,
        "solver": model["solver_result"],
        "files": {
            "solver_log": str(log_path),
            "model": str(run_dir / "model.json"),
            "train_predictions": str(train_csv),
            "test_predictions": str(test_csv),
        },
    }
    write_json(run_dir / "metrics.json", metrics)
    return metrics


def run_independent(
    solver: Path,
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: Sequence[str],
    time_grid: Sequence[float],
    alpha: Sequence[float],
    lambda_value: float,
    run_dir: Path,
    depth: int,
    backend: str,
    min_samples_leaf: int,
    min_weight_leaf: float,
    timeout_seconds: float,
    verbose: bool,
) -> Dict[str, Any]:
    k_count = len(time_grid)
    train_x = feature_matrix(train, feature_cols)
    test_x = feature_matrix(test, feature_cols)
    train_predictions = np.empty((len(train), k_count), dtype=float)
    test_predictions = np.empty((len(test), k_count), dtype=float)
    models: List[Dict[str, Any]] = []
    objective_total = 0.0
    weighted_sse_total = 0.0
    penalty_total = 0.0
    splits_total = 0
    runtime_total = 0.0
    wall_total = 0.0
    gpu_memory_peak = 0

    for horizon, (tau, a_k) in enumerate(zip(time_grid, alpha)):
        horizon_dir = run_dir / f"horizon_{horizon:03d}"
        horizon_dir.mkdir(parents=True, exist_ok=True)
        fixed_train = pd.DataFrame(
            {
                **{column: train[column].to_numpy(dtype=float) for column in feature_cols},
                "w": train[f"w{horizon}"].to_numpy(dtype=float),
                "z": train[f"z{horizon}"].to_numpy(dtype=float),
            }
        )
        fixed_train_path = horizon_dir / "train_solver.csv"
        fixed_train.to_csv(fixed_train_path, index=False)
        train_export = horizon_dir / "solver_train_predictions.csv"
        log_path = horizon_dir / "solver.log"
        command = [
            str(solver),
            "--csv",
            str(fixed_train_path),
            "--depth",
            str(depth),
            "--objective",
            "survival-brier",
            "--backend",
            backend,
            "--lambda",
            f"{(lambda_value / a_k):.17g}",
            "--min-samples-leaf",
            str(min_samples_leaf),
            "--min-weight-leaf",
            f"{min_weight_leaf:.17g}",
            "--tau",
            f"{tau:.17g}",
            "--write-predictions",
            str(train_export),
        ]
        fields = run_solver(command, log_path, timeout_seconds, verbose)
        tree = Depth2Tree.from_solver_fields(fields)
        leaf_map_scalar = extract_leaf_curve_map(
            train_export,
            expected_k=1,
            scalar_column="pred_survival_tau",
        )
        train_leaf = tree.route(train_x)
        test_leaf = tree.route(test_x)
        train_predictions[:, horizon] = apply_leaf_curve_map(
            train_leaf, leaf_map_scalar, 1
        )[:, 0]
        test_predictions[:, horizon] = apply_leaf_curve_map(
            test_leaf, leaf_map_scalar, 1
        )[:, 0]

        objective_total += a_k * float(fields["objective"])
        weighted_sse_total += a_k * float(fields["weighted_sse"])
        penalty_total += a_k * float(fields["penalty"])
        splits_total += int(fields.get("num_splits", 0))
        runtime_total += float(fields.get("runtime_ms", 0.0))
        wall_total += float(fields.get("wall_clock_ms", 0.0))
        gpu_memory_peak = max(
            gpu_memory_peak,
            int(fields.get("gpu_memory_bytes", 0)),
        )
        model = model_payload(tree, fields, leaf_map_scalar)
        model.update({"horizon_index": horizon, "tau": float(tau), "alpha": float(a_k)})
        write_json(horizon_dir / "model.json", model)
        models.append(model)

    train_frame = make_prediction_frame(train, None, train_predictions)
    test_frame = make_prediction_frame(test, None, test_predictions)
    train_csv = run_dir / "train_predictions.csv"
    test_csv = run_dir / "test_predictions.csv"
    train_frame.to_csv(train_csv, index=False)
    test_frame.to_csv(test_csv, index=False)
    train_metrics = evaluate_prediction_frame(train_frame, alpha)
    test_metrics = evaluate_prediction_frame(test_frame, alpha)
    loss_difference = consistency_check(
        weighted_sse_total,
        float(train_metrics["raw_integrated_weighted_brier_loss"]),
        "independent",
    )

    solver_summary = {
        "objective": objective_total,
        "weighted_sse": weighted_sse_total,
        "penalty": penalty_total,
        "num_splits": splits_total,
        "num_splits_mean": splits_total / k_count,
        "runtime_ms": runtime_total,
        "gpu_memory_bytes": gpu_memory_peak,
        "wall_clock_ms": wall_total,
        "global_optimality_certified": all(
            bool(model["solver_result"].get("global_optimality_certified", False))
            for model in models
        ),
    }
    model_payload_all = {
        "method": "independent",
        "lambda": lambda_value,
        "time_grid": list(map(float, time_grid)),
        "time_weights": list(map(float, alpha)),
        "training_loss_recomputation_abs_diff": loss_difference,
        "solver_summary": solver_summary,
        "horizon_models": models,
    }
    write_json(run_dir / "models.json", model_payload_all)
    metrics = {
        "method": "independent",
        "lambda": lambda_value,
        "train": train_metrics,
        "test": test_metrics,
        "solver": solver_summary,
        "files": {
            "models": str(run_dir / "models.json"),
            "train_predictions": str(train_csv),
            "test_predictions": str(test_csv),
        },
    }
    write_json(run_dir / "metrics.json", metrics)
    return metrics


def flatten_summary(metrics: Mapping[str, Any], run_dir: Path) -> Dict[str, Any]:
    train = metrics["train"]
    test = metrics["test"]
    solver = metrics["solver"]
    return {
        "method": metrics["method"],
        "lambda": metrics["lambda"],
        "objective": solver.get("objective"),
        "train_raw_loss": train.get("raw_integrated_weighted_brier_loss"),
        "train_ibs": train.get("ibs_grid"),
        "test_raw_loss": test.get("raw_integrated_weighted_brier_loss"),
        "test_ibs": test.get("ibs_grid"),
        "train_integrated_calibration_abs": train.get("integrated_calibration_abs"),
        "test_integrated_calibration_abs": test.get("integrated_calibration_abs"),
        "train_monotonic_violation_rate": train.get("monotonic_violation_rate"),
        "test_monotonic_violation_rate": test.get("monotonic_violation_rate"),
        "test_max_monotonic_violation": test.get("max_monotonic_violation"),
        "num_splits": solver.get("num_splits"),
        "num_splits_mean": solver.get("num_splits_mean", solver.get("num_splits")),
        "runtime_ms": solver.get("runtime_ms"),
        "gpu_memory_bytes": solver.get(
            "gpu_memory_bytes",
            0,
        ),
        "wall_clock_ms": solver.get("wall_clock_ms"),
        "global_optimality_certified": solver.get("global_optimality_certified"),
        "run_dir": str(run_dir),
    }


def main() -> int:
    args = build_parser().parse_args()
    prepared_dir = args.prepared_dir.resolve()
    solver = args.solver.resolve()
    output_dir = args.output_dir.resolve()
    if not solver.is_file():
        raise FileNotFoundError(f"Solver executable not found: {solver}")
    if args.depth not in (2, 3):
        raise ValueError(
            "TMLR multihorizon experiments support depth 2 or depth 3."
        )

    if args.depth == 3 and args.backend != "cuda":
        raise ValueError(
            "Depth 3 is CUDA-only; use --backend cuda."
        )

    if args.min_samples_leaf <= 0 or args.min_weight_leaf < 0.0:
        raise ValueError("Invalid leaf-size constraints.")

    metadata = read_json(prepared_dir / "metadata.json")
    time_grid = [float(value) for value in metadata["time_grid"]]
    alpha = [float(value) for value in metadata["time_weights"]]
    feature_cols = [str(value) for value in metadata["feature_columns_solver"]]
    train_path = prepared_dir / metadata["files"]["train"]
    test_path = prepared_dir / metadata["files"]["test"]
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    if len(indexed_columns(train.columns, "z")) != len(time_grid):
        raise ValueError("Prepared training data do not match metadata time grid.")

    lambdas = parse_float_list(args.lambda_values)
    if not lambdas or any(value < 0.0 for value in lambdas):
        raise ValueError("--lambda-values must contain nonnegative values.")
    methods = normalize_methods(args.methods)
    output_dir.mkdir(parents=True, exist_ok=True)

    stable_train = output_dir / "train_multihorizon.csv"
    stable_test = output_dir / "test_multihorizon.csv"
    shutil.copy2(train_path, stable_train)
    shutil.copy2(test_path, stable_test)
    shutil.copy2(prepared_dir / "metadata.json", output_dir / "metadata.json")

    summary_rows: List[Dict[str, Any]] = []
    for lambda_value in lambdas:
        lambda_dir = output_dir / f"lambda_{lambda_slug(lambda_value)}"
        for method in methods:
            run_dir = lambda_dir / method
            if run_dir.exists():
                if args.overwrite:
                    shutil.rmtree(run_dir)
                else:
                    raise FileExistsError(
                        f"Run directory exists: {run_dir}. Use --overwrite to replace it."
                    )
            run_dir.mkdir(parents=True, exist_ok=True)
            print(f"running method={method} lambda={lambda_value:.17g}")
            if method == "independent":
                metrics = run_independent(
                    solver,
                    train,
                    test,
                    feature_cols,
                    time_grid,
                    alpha,
                    lambda_value,
                    run_dir,
                    args.depth,
                    args.backend,
                    args.min_samples_leaf,
                    args.min_weight_leaf,
                    args.timeout_seconds,
                    args.verbose,
                )
            else:
                metrics = run_shared(
                    method,
                    solver,
                    train,
                    test,
                    stable_train,
                    feature_cols,
                    time_grid,
                    alpha,
                    lambda_value,
                    run_dir,
                    args.depth,
                    args.backend,
                    args.min_samples_leaf,
                    args.min_weight_leaf,
                    args.timeout_seconds,
                    args.verbose,
                )
            summary_rows.append(flatten_summary(metrics, run_dir))
            print(
                f"completed method={method} lambda={lambda_value:.17g} "
                f"test_ibs={metrics['test']['ibs_grid']:.10g}"
            )

    summary = pd.DataFrame(summary_rows)
    summary.sort_values(["lambda", "method"], inplace=True)
    summary.to_csv(output_dir / "summary.csv", index=False)
    print(f"summary={output_dir / 'summary.csv'}")
    print("note=lambda selection must use validation or cross-validation, not this test summary")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.TimeoutExpired as exc:
        print(f"ERROR: solver timeout after {exc.timeout} seconds", file=sys.stderr)
        raise SystemExit(2)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)

#!/usr/bin/env python3
"""Leakage-safe train/validation/test selection for multi-horizon survival trees.

This script orchestrates the existing tools without changing them:

1. Create an event-stratified train/validation/test split.
2. Estimate the censoring KM curve on train only and prepare train/validation IPCW data.
3. Fit every requested method and lambda on train; select lambda using validation IBS only.
4. Re-estimate preprocessing/IPCW on train+validation, keeping the original time grid fixed.
5. Refit each method with its selected penalty and evaluate once on the held-out test set.

The final penalty can be rescaled by integrated IPCW mass so that a lambda selected
for a summed loss retains approximately the same per-unit-mass regularization after
retraining on train+validation.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd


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


def parse_csv_tokens(raw: str | None) -> List[str]:
    if raw is None:
        return []
    return [token.strip() for token in raw.split(",") if token.strip()]


def parse_float_tokens(raw: str) -> List[float]:
    values = [float(token) for token in parse_csv_tokens(raw)]
    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError("Expected a nonempty comma-separated list of finite numbers.")
    return values


def normalize_methods(raw: str) -> List[str]:
    methods: List[str] = []
    for token in parse_csv_tokens(raw):
        key = token.lower()
        if key not in METHOD_ALIASES:
            raise ValueError(f"Unknown method {token!r}.")
        method = METHOD_ALIASES[key]
        if method not in methods:
            methods.append(method)
    if not methods:
        raise ValueError("At least one method is required.")
    return methods


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return payload


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def coerce_event(series: pd.Series, name: str) -> np.ndarray:
    if pd.api.types.is_bool_dtype(series):
        values = series.astype(int).to_numpy(dtype=int)
    else:
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.isna().any():
            lowered = series.astype(str).str.strip().str.lower()
            mapping = {
                "true": 1,
                "false": 0,
                "event": 1,
                "censored": 0,
                "dead": 1,
                "alive": 0,
                "yes": 1,
                "no": 0,
            }
            numeric = lowered.map(mapping)
        if numeric.isna().any():
            examples = series[numeric.isna()].head(5).tolist()
            raise ValueError(f"Could not parse event column {name!r}; examples: {examples}")
        values = numeric.to_numpy(dtype=int)
    if not np.all(np.isin(values, [0, 1])):
        raise ValueError(f"Event column {name!r} must contain only 0/1 values.")
    return values


def allocate_three_way_counts(
    n: int,
    train_fraction: float,
    validation_fraction: float,
) -> Tuple[int, int, int]:
    test_fraction = 1.0 - train_fraction - validation_fraction
    quotas = np.asarray(
        [train_fraction * n, validation_fraction * n, test_fraction * n],
        dtype=float,
    )
    counts = np.floor(quotas).astype(int)
    remainder = n - int(counts.sum())
    fractional = quotas - counts
    for index in np.argsort(-fractional, kind="stable")[:remainder]:
        counts[index] += 1

    if n >= 3:
        for target in range(3):
            if counts[target] > 0:
                continue
            donors = [index for index in range(3) if counts[index] > 1]
            if donors:
                donor = max(donors, key=lambda index: counts[index])
                counts[donor] -= 1
                counts[target] += 1
    if int(counts.sum()) != n or np.any(counts < 0):
        raise RuntimeError("Internal three-way allocation error.")
    return int(counts[0]), int(counts[1]), int(counts[2])


def stratified_three_way_split(
    frame: pd.DataFrame,
    event_col: str,
    train_fraction: float,
    validation_fraction: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("--train-fraction must lie strictly between zero and one.")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("--validation-fraction must lie strictly between zero and one.")
    if train_fraction + validation_fraction >= 1.0:
        raise ValueError("train and validation fractions must sum to less than one.")
    if len(frame) < 3:
        raise ValueError("At least three rows are required for train/validation/test splitting.")

    event = coerce_event(frame[event_col], event_col)
    rng = np.random.default_rng(seed)
    split_indices: Dict[str, List[int]] = {"train": [], "validation": [], "test": []}
    allocation_by_event: Dict[str, Dict[str, int]] = {}

    for status in (0, 1):
        indices = np.flatnonzero(event == status)
        rng.shuffle(indices)
        n_train, n_validation, n_test = allocate_three_way_counts(
            len(indices), train_fraction, validation_fraction
        )
        split_indices["train"].extend(indices[:n_train].tolist())
        split_indices["validation"].extend(
            indices[n_train : n_train + n_validation].tolist()
        )
        split_indices["test"].extend(indices[n_train + n_validation :].tolist())
        allocation_by_event[str(status)] = {
            "total": int(len(indices)),
            "train": n_train,
            "validation": n_validation,
            "test": n_test,
        }

    if any(len(split_indices[name]) == 0 for name in split_indices):
        all_indices = np.arange(len(frame))
        rng.shuffle(all_indices)
        n_train, n_validation, _ = allocate_three_way_counts(
            len(frame), train_fraction, validation_fraction
        )
        split_indices = {
            "train": all_indices[:n_train].tolist(),
            "validation": all_indices[n_train : n_train + n_validation].tolist(),
            "test": all_indices[n_train + n_validation :].tolist(),
        }
        allocation_by_event["fallback_global"] = {
            name: len(indices) for name, indices in split_indices.items()
        }

    for values in split_indices.values():
        values.sort()
    combined = (
        split_indices["train"]
        + split_indices["validation"]
        + split_indices["test"]
    )
    if sorted(combined) != list(range(len(frame))):
        raise RuntimeError("Three-way split is not a partition of the input rows.")

    train = frame.iloc[split_indices["train"]].reset_index(drop=True)
    validation = frame.iloc[split_indices["validation"]].reset_index(drop=True)
    test = frame.iloc[split_indices["test"]].reset_index(drop=True)
    manifest = {
        "seed": seed,
        "train_fraction": train_fraction,
        "validation_fraction": validation_fraction,
        "test_fraction": 1.0 - train_fraction - validation_fraction,
        "n_total": int(len(frame)),
        "n_train": int(len(train)),
        "n_validation": int(len(validation)),
        "n_test": int(len(test)),
        "allocation_by_event": allocation_by_event,
        "source_row_indices": split_indices,
    }
    return train, validation, test, manifest


def run_command(
    command: Sequence[str],
    log_path: Path,
    timeout_seconds: float,
    verbose: bool,
) -> None:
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
    elapsed = time.perf_counter() - start
    log_path.write_text(completed.stdout, encoding="utf-8")
    if verbose:
        print("$ " + " ".join(command))
        print(completed.stdout)
    if completed.returncode != 0:
        raise RuntimeError(
            f"Command failed with exit code {completed.returncode}: {' '.join(command)}\n"
            f"See {log_path}."
        )
    print(f"completed command in {elapsed:.3f}s: {command[1] if len(command) > 1 else command[0]}")


def prepare_common_arguments(args: argparse.Namespace) -> List[str]:
    command: List[str] = [
        "--time-col",
        args.time_col,
        "--event-col",
        args.event_col,
        "--missing-policy",
        args.missing_policy,
        "--small-g-policy",
        args.small_g_policy,
        "--min-censor-survival",
        f"{args.min_censor_survival:.17g}",
        "--max-ipcw-weight",
        f"{args.max_ipcw_weight:.17g}",
        "--overwrite",
    ]
    if args.id_col:
        command.extend(["--id-col", args.id_col])
    if args.feature_cols:
        command.extend(["--feature-cols", args.feature_cols])
    if args.exclude_cols:
        command.extend(["--exclude-cols", args.exclude_cols])
    return command


def selection_grid_arguments(args: argparse.Namespace) -> List[str]:
    if args.time_grid:
        grid_args = ["--time-grid", args.time_grid]
    else:
        grid_args = [
            "--num-horizons",
            str(args.num_horizons),
            "--grid-min-quantile",
            f"{args.grid_min_quantile:.17g}",
            "--grid-max-quantile",
            f"{args.grid_max_quantile:.17g}",
        ]
    if args.time_weights:
        grid_args.extend(["--time-weights", args.time_weights])
    else:
        grid_args.extend(["--time-weighting", args.time_weighting])
    return grid_args


def integrated_weight_mass(prepared_dir: Path) -> float:
    metadata = read_json(prepared_dir / "metadata.json")
    alpha = np.asarray(metadata["time_weights"], dtype=float)
    train_path = prepared_dir / str(metadata["files"]["train"])
    frame = pd.read_csv(train_path)
    weight_columns = [f"w{index}" for index in range(len(alpha))]
    missing = [column for column in weight_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Prepared data are missing weight columns: {missing}")
    weights = frame[weight_columns].to_numpy(dtype=float)
    mass = float(np.sum(weights * alpha[None, :]))
    if not math.isfinite(mass) or mass <= 0.0:
        raise ValueError(f"Invalid integrated IPCW mass {mass} in {prepared_dir}.")
    return mass


def choose_lambda_rows(
    summary: pd.DataFrame,
    methods: Sequence[str],
    tolerance: float,
    prefer_larger: bool = False,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    required = {"method", "lambda", "test_ibs", "num_splits"}
    missing = sorted(required - set(summary.columns))
    if missing:
        raise ValueError(f"Selection summary is missing columns: {missing}")

    annotated = summary.copy()
    annotated.rename(
        columns={
            "test_ibs": "validation_ibs",
            "test_raw_loss": "validation_raw_loss",
            "test_integrated_calibration_abs": "validation_integrated_calibration_abs",
            "test_monotonic_violation_rate": "validation_monotonic_violation_rate",
            "test_max_monotonic_violation": "validation_max_monotonic_violation",
        },
        inplace=True,
    )
    annotated["selected"] = False
    selections: List[Dict[str, Any]] = []

    for method in methods:
        group = annotated[annotated["method"] == method].copy()
        if group.empty:
            raise ValueError(f"No validation rows found for method {method!r}.")
        group = group[np.isfinite(group["validation_ibs"].to_numpy(dtype=float))]
        if group.empty:
            raise ValueError(f"No finite validation IBS values for method {method!r}.")
        best_ibs = float(group["validation_ibs"].min())
        threshold = best_ibs + tolerance * (1.0 + abs(best_ibs))
        candidates = group[group["validation_ibs"] <= threshold].copy()
        candidates["_splits"] = pd.to_numeric(candidates["num_splits"], errors="coerce").fillna(np.inf)
        candidates["_lambda"] = pd.to_numeric(candidates["lambda"], errors="raise")
        candidates.sort_values(
            ["_splits", "_lambda", "runtime_ms"],
            ascending=[True, not prefer_larger, True],
            inplace=True,
            kind="stable",
        )
        chosen = candidates.iloc[0]
        mask = (
            (annotated["method"] == method)
            & np.isclose(
                annotated["lambda"].to_numpy(dtype=float),
                float(chosen["lambda"]),
                rtol=0.0,
                atol=1e-14,
            )
        )
        annotated.loc[mask, "selected"] = True
        selections.append(
            {
                "method": method,
                "selected_lambda": float(chosen["lambda"]),
                "validation_ibs": float(chosen["validation_ibs"]),
                "validation_train_ibs": float(chosen["train_ibs"]),
                "validation_num_splits": int(chosen["num_splits"]),
                "validation_monotonic_violation_rate": float(
                    chosen.get("validation_monotonic_violation_rate", float("nan"))
                ),
                "global_optimality_certified": bool(
                    chosen.get("global_optimality_certified", False)
                ),
                "selection_threshold": threshold,
            }
        )
    return annotated, selections


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train/validation/test selection for multi-horizon survival trees."
    )
    parser.add_argument("--input", required=True, type=Path, help="Full raw survival CSV.")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--solver", required=True, type=Path)
    parser.add_argument("--time-col", required=True)
    parser.add_argument("--event-col", required=True)
    parser.add_argument("--id-col", default=None)
    parser.add_argument("--feature-cols", default=None)
    parser.add_argument("--exclude-cols", default=None)
    parser.add_argument("--time-grid", default=None)
    parser.add_argument("--num-horizons", type=int, default=8)
    parser.add_argument("--grid-min-quantile", type=float, default=0.10)
    parser.add_argument("--grid-max-quantile", type=float, default=0.90)
    parser.add_argument("--time-weighting", choices=("uniform", "trapezoid"), default="uniform")
    parser.add_argument("--time-weights", default=None)
    parser.add_argument("--train-fraction", type=float, default=0.60)
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--missing-policy", choices=("error", "drop", "median"), default="median")
    parser.add_argument("--small-g-policy", choices=("error", "clip", "zero"), default="error")
    parser.add_argument("--min-censor-survival", type=float, default=1e-6)
    parser.add_argument("--max-ipcw-weight", type=float, default=0.0)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--backend", choices=("cpu-reference", "cuda"), default="cpu-reference")
    parser.add_argument("--lambda-values", default="0,0.5,2,5,10,20,40")
    parser.add_argument(
        "--methods",
        default="independent,shared-unconstrained,shared-monotone",
    )
    parser.add_argument("--min-samples-leaf", type=int, default=1)
    parser.add_argument("--min-weight-leaf", type=float, default=0.0)
    parser.add_argument("--selection-tolerance", type=float, default=1e-12)
    parser.add_argument(
        "--final-lambda-scaling",
        choices=("ipcw-mass", "sample-size", "none"),
        default="ipcw-mass",
        help=(
            "Rescale selected lambda for train+validation refitting. ipcw-mass "
            "preserves penalty per integrated IPCW mass; sample-size uses row counts."
        ),
    )
    parser.add_argument("--timeout-seconds", type=float, default=3600.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--prefer-larger", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    input_path = args.input.resolve()
    output_dir = args.output_dir.resolve()
    solver = args.solver.resolve()
    if not args.prepare_only and not solver.is_file():
        raise FileNotFoundError(solver)
    script_dir = Path(__file__).resolve().parent
    prepare_script = script_dir / "ipcw.py"
    runner_script = script_dir / "train.py"

    for path, label in (
        (input_path, "input CSV"),
        (prepare_script, "preparer"),
        (runner_script, "runner"),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {label}: {path}")
    if args.selection_tolerance < 0.0:
        raise ValueError("--selection-tolerance must be nonnegative.")
    lambdas = parse_float_tokens(args.lambda_values)
    if any(value < 0.0 for value in lambdas):
        raise ValueError("--lambda-values must be nonnegative.")
    methods = normalize_methods(args.methods)

    if output_dir.exists() and any(output_dir.iterdir()):
        if not args.overwrite:
            raise FileExistsError(
                f"Output directory {output_dir} is not empty. Use --overwrite to replace it."
            )
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(input_path)
    if args.time_col not in raw.columns or args.event_col not in raw.columns:
        raise ValueError("Input does not contain the requested time/event columns.")
    train, validation, test, split_manifest = stratified_three_way_split(
        raw,
        args.event_col,
        args.train_fraction,
        args.validation_fraction,
        args.seed,
    )

    splits_dir = output_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    train_raw_path = splits_dir / "train_raw.csv"
    validation_raw_path = splits_dir / "validation_raw.csv"
    test_raw_path = splits_dir / "test_raw.csv"
    train_validation_raw_path = splits_dir / "train_validation_raw.csv"
    train.to_csv(train_raw_path, index=False)
    validation.to_csv(validation_raw_path, index=False)
    test.to_csv(test_raw_path, index=False)
    pd.concat([train, validation], ignore_index=True).to_csv(
        train_validation_raw_path, index=False
    )
    write_json(splits_dir / "split_manifest.json", split_manifest)

    common_prepare = prepare_common_arguments(args)
    selection_prepared = output_dir / "selection_prepared"
    selection_prepare_command = [
        sys.executable,
        str(prepare_script),
        "--input",
        str(train_raw_path),
        "--test-input",
        str(validation_raw_path),
        "--output-dir",
        str(selection_prepared),
        *common_prepare,
        *selection_grid_arguments(args),
    ]
    run_command(
        selection_prepare_command,
        output_dir / "logs" / "prepare_selection.log",
        args.timeout_seconds,
        args.verbose,
    )

    selection_metadata = read_json(selection_prepared / "metadata.json")
    fixed_grid = [float(value) for value in selection_metadata["time_grid"]]
    fixed_alpha = [float(value) for value in selection_metadata["time_weights"]]

    final_prepared = output_dir / "final_prepared"
    final_prepare_command = [
        sys.executable,
        str(prepare_script),
        "--input",
        str(train_validation_raw_path),
        "--test-input",
        str(test_raw_path),
        "--output-dir",
        str(final_prepared),
        *common_prepare,
        "--time-grid",
        ",".join(f"{value:.17g}" for value in fixed_grid),
        "--time-weights",
        ",".join(f"{value:.17g}" for value in fixed_alpha),
    ]
    run_command(
        final_prepare_command,
        output_dir / "logs" / "prepare_final.log",
        args.timeout_seconds,
        args.verbose,
    )

    if args.prepare_only:
        return 0
    selection_runs = output_dir / "selection_runs"
    selection_run_command = [
        sys.executable,
        str(runner_script),
        "--prepared-dir",
        str(selection_prepared),
        "--solver",
        str(solver),
        "--output-dir",
        str(selection_runs),
        "--depth",
        str(args.depth),
        "--backend",
        args.backend,
        "--lambda-values",
        ",".join(f"{value:.17g}" for value in lambdas),
        "--methods",
        ",".join(methods),
        "--min-samples-leaf",
        str(args.min_samples_leaf),
        "--min-weight-leaf",
        f"{args.min_weight_leaf:.17g}",
        "--timeout-seconds",
        f"{args.timeout_seconds:.17g}",
        "--overwrite",
    ]
    if args.verbose:
        selection_run_command.append("--verbose")
    run_command(
        selection_run_command,
        output_dir / "logs" / "run_selection.log",
        max(args.timeout_seconds, args.timeout_seconds * len(lambdas) * len(methods)),
        args.verbose,
    )

    selection_summary = pd.read_csv(selection_runs / "summary.csv")
    annotated_selection, selections = choose_lambda_rows(
        selection_summary, methods, args.selection_tolerance, args.prefer_larger
    )
    annotated_selection.to_csv(output_dir / "selection_summary.csv", index=False)

    selection_mass = integrated_weight_mass(selection_prepared)
    final_mass = integrated_weight_mass(final_prepared)
    if args.final_lambda_scaling == "ipcw-mass":
        lambda_scale = final_mass / selection_mass
    elif args.final_lambda_scaling == "sample-size":
        lambda_scale = len(train) + len(validation)
        lambda_scale /= len(train)
    else:
        lambda_scale = 1.0
    if not math.isfinite(lambda_scale) or lambda_scale <= 0.0:
        raise ValueError(f"Invalid final lambda scale {lambda_scale}.")

    final_rows: List[pd.Series] = []
    final_root = output_dir / "final_runs"
    for selection in selections:
        method = str(selection["method"])
        selected_lambda = float(selection["selected_lambda"])
        final_lambda = selected_lambda * lambda_scale
        method_output = final_root / method
        final_command = [
            sys.executable,
            str(runner_script),
            "--prepared-dir",
            str(final_prepared),
            "--solver",
            str(solver),
            "--output-dir",
            str(method_output),
            "--depth",
            str(args.depth),
            "--backend",
            args.backend,
            "--lambda-values",
            f"{final_lambda:.17g}",
            "--methods",
            method,
            "--min-samples-leaf",
            str(args.min_samples_leaf),
            "--min-weight-leaf",
            f"{args.min_weight_leaf:.17g}",
            "--timeout-seconds",
            f"{args.timeout_seconds:.17g}",
            "--overwrite",
        ]
        if args.verbose:
            final_command.append("--verbose")
        run_command(
            final_command,
            output_dir / "logs" / f"run_final_{method}.log",
            max(args.timeout_seconds, args.timeout_seconds * 2.0),
            args.verbose,
        )
        row = pd.read_csv(method_output / "summary.csv").iloc[0].copy()
        row["selected_lambda"] = selected_lambda
        row["final_lambda"] = final_lambda
        row["lambda_scale"] = lambda_scale
        row["selection_validation_ibs"] = selection["validation_ibs"]
        row["selection_validation_num_splits"] = selection["validation_num_splits"]
        row["selection_global_optimality_certified"] = selection[
            "global_optimality_certified"
        ]
        row["seed"] = args.seed
        final_rows.append(row)
        selection["final_lambda"] = final_lambda
        selection["lambda_scale"] = lambda_scale

    final_summary = pd.DataFrame(final_rows)
    final_summary.sort_values("method", inplace=True)
    final_summary.to_csv(output_dir / "final_summary.csv", index=False)

    experiment = {
        "format_version": 2,
        "protocol": "train_validation_test",
        "input": str(input_path),
        "output_dir": str(output_dir),
        "seed": args.seed,
        "methods": methods,
        "lambda_grid": lambdas,
        "selection_metric": "validation_ibs",
        "selection_rule": (
            "minimum validation IBS; within tolerance choose fewer splits, "
            f"then {'larger' if args.prefer_larger else 'smaller'} lambda, then shorter runtime"
        ),
        "selection_tolerance": args.selection_tolerance,
        "final_lambda_scaling": args.final_lambda_scaling,
        "lambda_scale": lambda_scale,
        "selection_integrated_ipcw_mass": selection_mass,
        "final_integrated_ipcw_mass": final_mass,
        "time_grid_fixed_from_training_split": fixed_grid,
        "time_weights_fixed_from_training_split": fixed_alpha,
        "split": split_manifest,
        "selected_models": selections,
        "files": {
            "selection_summary": "selection_summary.csv",
            "final_summary": "final_summary.csv",
            "split_manifest": "splits/split_manifest.json",
            "selection_prepared": "selection_prepared",
            "selection_runs": "selection_runs",
            "final_prepared": "final_prepared",
            "final_runs": "final_runs",
        },
    }
    write_json(output_dir / "experiment.json", experiment)

    print(f"selection_summary={output_dir / 'selection_summary.csv'}")
    for selection in selections:
        print(
            "selected "
            f"method={selection['method']} "
            f"lambda={selection['selected_lambda']:.17g} "
            f"validation_ibs={selection['validation_ibs']:.10g} "
            f"final_lambda={selection['final_lambda']:.17g}"
        )
    print(f"final_summary={output_dir / 'final_summary.csv'}")
    print("test set was evaluated only after lambda selection")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.TimeoutExpired as exc:
        print(f"ERROR: command timeout after {exc.timeout} seconds", file=sys.stderr)
        raise SystemExit(2)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)

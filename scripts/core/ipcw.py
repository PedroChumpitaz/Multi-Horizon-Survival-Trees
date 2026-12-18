#!/usr/bin/env python3
"""Prepare train/test CSV files for multi-horizon IPCW survival trees.

The censoring distribution is estimated once on the training split using a
marginal Kaplan--Meier estimator. The same estimator is then used to construct
training and test weights, avoiding test-set leakage.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from common import parse_float_list, parse_str_list, write_json


@dataclass
class CensoringKM:
    times: np.ndarray
    g_before: np.ndarray
    g_after: np.ndarray

    @classmethod
    def fit(cls, observed_time: np.ndarray, event: np.ndarray) -> "CensoringKM":
        if observed_time.ndim != 1 or event.ndim != 1 or len(observed_time) != len(event):
            raise ValueError("observed_time and event must be one-dimensional arrays of equal length.")
        if len(observed_time) == 0:
            raise ValueError("Cannot estimate censoring survival from an empty sample.")

        unique_times = np.unique(observed_time)
        before: List[float] = []
        after: List[float] = []
        survival = 1.0
        for time in unique_times:
            at_risk = int(np.sum(observed_time >= time))
            censor_events = int(np.sum((observed_time == time) & (event == 0)))
            if at_risk <= 0:
                raise RuntimeError("Internal Kaplan--Meier risk-set error.")
            before.append(survival)
            survival *= 1.0 - censor_events / at_risk
            survival = max(0.0, survival)
            after.append(survival)
        return cls(
            times=unique_times.astype(float),
            g_before=np.asarray(before, dtype=float),
            g_after=np.asarray(after, dtype=float),
        )

    def g_ge(self, time: float) -> float:
        """Estimate P(C >= time), the left limit at an observed time."""
        index = bisect.bisect_left(self.times.tolist(), float(time)) - 1
        return 1.0 if index < 0 else float(self.g_after[index])

    def g_gt(self, time: float) -> float:
        """Estimate P(C > time), including any censoring jump at time."""
        index = bisect.bisect_right(self.times.tolist(), float(time)) - 1
        return 1.0 if index < 0 else float(self.g_after[index])

    def to_dict(self) -> Dict[str, object]:
        return {
            "times": self.times.tolist(),
            "g_before": self.g_before.tolist(),
            "g_after": self.g_after.tolist(),
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create train/test multi-horizon survival CSV files with marginal "
            "Kaplan--Meier IPCW weights."
        )
    )
    parser.add_argument("--input", required=True, type=Path, help="Training source CSV or full source CSV.")
    parser.add_argument("--test-input", type=Path, default=None, help="Optional separate test CSV.")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--time-col", required=True)
    parser.add_argument("--event-col", required=True)
    parser.add_argument("--id-col", default=None)
    parser.add_argument(
        "--feature-cols",
        default=None,
        help="Comma-separated feature columns. Default: all numeric non-reserved columns.",
    )
    parser.add_argument("--exclude-cols", default=None, help="Additional comma-separated columns to exclude.")
    parser.add_argument("--time-grid", default=None, help="Explicit increasing grid, for example 30,90,180.")
    parser.add_argument("--num-horizons", type=int, default=8)
    parser.add_argument("--grid-min-quantile", type=float, default=0.10)
    parser.add_argument("--grid-max-quantile", type=float, default=0.90)
    parser.add_argument(
        "--time-weighting",
        choices=("uniform", "trapezoid"),
        default="uniform",
        help="Weights are normalized to sum to one.",
    )
    parser.add_argument("--time-weights", default=None, help="Explicit positive weights, normalized to sum to one.")
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--missing-policy",
        choices=("error", "drop", "median"),
        default="median",
    )
    parser.add_argument(
        "--small-g-policy",
        choices=("error", "clip", "zero"),
        default="error",
    )
    parser.add_argument("--min-censor-survival", type=float, default=1e-6)
    parser.add_argument(
        "--max-ipcw-weight",
        type=float,
        default=0.0,
        help="If positive, truncate all IPCW weights at this value.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def coerce_event(series: pd.Series, name: str) -> np.ndarray:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int).to_numpy(dtype=int)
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
        bad = series[numeric.isna()].head(5).tolist()
        raise ValueError(f"Could not parse event column {name!r}; examples: {bad}")
    values = numeric.to_numpy(dtype=int)
    if not np.all(np.isin(values, [0, 1])):
        raise ValueError(f"Event column {name!r} must contain only 0/1 values.")
    return values


def choose_features(
    frame: pd.DataFrame,
    time_col: str,
    event_col: str,
    id_col: Optional[str],
    feature_arg: Optional[str],
    exclude_arg: Optional[str],
) -> List[str]:
    requested = parse_str_list(feature_arg)
    excluded = set(parse_str_list(exclude_arg))
    excluded.update({time_col, event_col, "__source_index"})
    if id_col:
        excluded.add(id_col)
    if requested:
        missing = [column for column in requested if column not in frame.columns]
        if missing:
            raise ValueError(f"Requested feature columns are missing: {missing}")
        overlap = [column for column in requested if column in excluded]
        if overlap:
            raise ValueError(f"Requested features are reserved/excluded: {overlap}")
        return requested
    candidates = [
        str(column)
        for column in frame.columns
        if str(column) not in excluded and pd.api.types.is_numeric_dtype(frame[column])
    ]
    if not candidates:
        raise ValueError("No numeric feature columns remain after exclusions.")
    return candidates


def handle_missing(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: Sequence[str],
    time_col: str,
    event_col: str,
    policy: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float]]:
    required = list(feature_cols) + [time_col, event_col]
    for name, frame in (("train", train), ("test", test)):
        missing_cols = [column for column in required if column not in frame.columns]
        if missing_cols:
            raise ValueError(f"{name} data are missing columns: {missing_cols}")

    train = train.copy()
    test = test.copy()
    train[time_col] = pd.to_numeric(train[time_col], errors="coerce")
    test[time_col] = pd.to_numeric(test[time_col], errors="coerce")
    for column in feature_cols:
        train[column] = pd.to_numeric(train[column], errors="coerce")
        test[column] = pd.to_numeric(test[column], errors="coerce")

    if policy == "error":
        for name, frame in (("train", train), ("test", test)):
            if frame[required].isna().any().any():
                counts = frame[required].isna().sum()
                raise ValueError(f"Missing values in {name}: {counts[counts > 0].to_dict()}")
        return train, test, {}

    if policy == "drop":
        train = train.dropna(subset=required).reset_index(drop=True)
        test = test.dropna(subset=required).reset_index(drop=True)
        if train.empty or test.empty:
            raise ValueError("Missing-value dropping produced an empty train or test set.")
        return train, test, {}

    for name, frame in (("train", train), ("test", test)):
        if frame[[time_col, event_col]].isna().any().any():
            raise ValueError(f"Missing time/event values are not imputed in {name} data.")
    medians: Dict[str, float] = {}
    for column in feature_cols:
        median = float(train[column].median())
        if not math.isfinite(median):
            raise ValueError(f"Feature {column!r} has no finite training median.")
        medians[column] = median
        train[column] = train[column].fillna(median)
        test[column] = test[column].fillna(median)
    return train, test, medians


def stratified_split(frame: pd.DataFrame, event_col: str, fraction: float, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if not 0.0 < fraction < 1.0:
        raise ValueError("--train-fraction must lie strictly between zero and one.")
    event = coerce_event(frame[event_col], event_col)
    rng = np.random.default_rng(seed)
    train_indices: List[int] = []
    test_indices: List[int] = []
    for status in (0, 1):
        indices = np.flatnonzero(event == status)
        rng.shuffle(indices)
        if len(indices) == 0:
            continue
        count = int(round(fraction * len(indices)))
        if len(indices) >= 2:
            count = min(max(1, count), len(indices) - 1)
        else:
            count = 1
        train_indices.extend(indices[:count].tolist())
        test_indices.extend(indices[count:].tolist())
    if not test_indices:
        all_indices = np.arange(len(frame))
        rng.shuffle(all_indices)
        cut = min(max(1, int(round(fraction * len(frame)))), len(frame) - 1)
        train_indices = all_indices[:cut].tolist()
        test_indices = all_indices[cut:].tolist()
    train_indices.sort()
    test_indices.sort()
    return (
        frame.iloc[train_indices].reset_index(drop=False).rename(columns={"index": "__source_index"}),
        frame.iloc[test_indices].reset_index(drop=False).rename(columns={"index": "__source_index"}),
    )


def derive_time_grid(
    train_time: np.ndarray,
    train_event: np.ndarray,
    explicit: Sequence[float],
    num_horizons: int,
    q_min: float,
    q_max: float,
) -> np.ndarray:
    if explicit:
        grid = np.asarray(explicit, dtype=float)
    else:
        if num_horizons <= 0:
            raise ValueError("--num-horizons must be positive.")
        if not 0.0 <= q_min < q_max <= 1.0:
            raise ValueError("Grid quantiles must satisfy 0 <= min < max <= 1.")
        base = train_time[train_event == 1]
        if base.size < 2:
            base = train_time
        quantiles = np.linspace(q_min, q_max, num_horizons)
        grid = np.quantile(base, quantiles)
        grid = np.unique(grid.astype(float))
    if grid.size == 0 or not np.all(np.isfinite(grid)):
        raise ValueError("The time grid is empty or non-finite.")
    if np.any(np.diff(grid) <= 0.0):
        raise ValueError("The time grid must be strictly increasing.")
    if np.any(grid < 0.0):
        raise ValueError("Prediction times must be nonnegative.")
    return grid


def derive_time_weights(grid: np.ndarray, explicit: Sequence[float], method: str) -> np.ndarray:
    k = len(grid)
    if explicit:
        alpha = np.asarray(explicit, dtype=float)
        if alpha.shape != (k,):
            raise ValueError(f"Expected {k} explicit time weights, got {len(alpha)}.")
    elif method == "uniform" or k == 1:
        alpha = np.ones(k, dtype=float)
    else:
        alpha = np.empty(k, dtype=float)
        alpha[0] = 0.5 * (grid[1] - grid[0])
        alpha[-1] = 0.5 * (grid[-1] - grid[-2])
        if k > 2:
            alpha[1:-1] = 0.5 * (grid[2:] - grid[:-2])
    if not np.all(np.isfinite(alpha)) or np.any(alpha <= 0.0):
        raise ValueError("All time weights must be finite and positive.")
    return alpha / np.sum(alpha)


def safe_inverse_denominator(
    denominator: float,
    minimum: float,
    policy: str,
    context: str,
    diagnostics: Dict[str, int],
) -> Optional[float]:
    if denominator >= minimum:
        return denominator
    diagnostics["small_g_count"] = diagnostics.get("small_g_count", 0) + 1
    if policy == "error":
        raise ValueError(
            f"Censoring survival {denominator:.6g} below minimum {minimum:.6g} at {context}. "
            "Use an earlier grid, --small-g-policy clip, or --small-g-policy zero."
        )
    if policy == "zero":
        return None
    diagnostics["clipped_g_count"] = diagnostics.get("clipped_g_count", 0) + 1
    return minimum


def construct_ipcw(
    observed_time: np.ndarray,
    event: np.ndarray,
    grid: np.ndarray,
    censor_km: CensoringKM,
    minimum_g: float,
    small_g_policy: str,
    max_weight: float,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    n = len(observed_time)
    k = len(grid)
    z = np.zeros((n, k), dtype=float)
    w = np.zeros((n, k), dtype=float)
    diagnostics: Dict[str, int] = {"small_g_count": 0, "clipped_g_count": 0, "truncated_weight_count": 0}

    for row in range(n):
        t = float(observed_time[row])
        d = int(event[row])
        for horizon, tau in enumerate(grid):
            z[row, horizon] = 1.0 if t > tau else 0.0
            denominator: Optional[float]
            if t > tau:
                denominator = safe_inverse_denominator(
                    censor_km.g_gt(float(tau)),
                    minimum_g,
                    small_g_policy,
                    f"row={row}, survivor horizon={tau}",
                    diagnostics,
                )
            elif d == 1 and t <= tau:
                denominator = safe_inverse_denominator(
                    censor_km.g_ge(t),
                    minimum_g,
                    small_g_policy,
                    f"row={row}, event time={t}",
                    diagnostics,
                )
            else:
                denominator = None
            weight = 0.0 if denominator is None else 1.0 / denominator
            if max_weight > 0.0 and weight > max_weight:
                weight = max_weight
                diagnostics["truncated_weight_count"] += 1
            w[row, horizon] = weight
    return z, w, diagnostics


def solver_frame(
    source: pd.DataFrame,
    feature_cols: Sequence[str],
    z: np.ndarray,
    w: np.ndarray,
) -> pd.DataFrame:
    payload: Dict[str, np.ndarray] = {}
    for index, column in enumerate(feature_cols):
        payload[f"x{index}"] = source[column].to_numpy(dtype=float)
    for horizon in range(z.shape[1]):
        payload[f"z{horizon}"] = z[:, horizon]
    for horizon in range(w.shape[1]):
        payload[f"w{horizon}"] = w[:, horizon]
    return pd.DataFrame(payload)


def main() -> int:
    args = build_parser().parse_args()
    output_dir: Path = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"Output directory {output_dir} is not empty. Use --overwrite to replace generated files."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    full = pd.read_csv(args.input)
    if args.time_col not in full.columns or args.event_col not in full.columns:
        raise ValueError("Input does not contain the requested time/event columns.")

    if args.test_input is None:
        train, test = stratified_split(full, args.event_col, args.train_fraction, args.seed)
    else:
        train = full.reset_index(drop=False).rename(columns={"index": "__source_index"})
        test_raw = pd.read_csv(args.test_input)
        test = test_raw.reset_index(drop=False).rename(columns={"index": "__source_index"})

    feature_cols = choose_features(
        train,
        args.time_col,
        args.event_col,
        args.id_col,
        args.feature_cols,
        args.exclude_cols,
    )
    train, test, medians = handle_missing(
        train,
        test,
        feature_cols,
        args.time_col,
        args.event_col,
        args.missing_policy,
    )

    train_time = train[args.time_col].to_numpy(dtype=float)
    test_time = test[args.time_col].to_numpy(dtype=float)
    if np.any(train_time < 0.0) or np.any(test_time < 0.0):
        raise ValueError("Observed times must be nonnegative.")
    train_event = coerce_event(train[args.event_col], args.event_col)
    test_event = coerce_event(test[args.event_col], args.event_col)

    grid = derive_time_grid(
        train_time,
        train_event,
        parse_float_list(args.time_grid),
        args.num_horizons,
        args.grid_min_quantile,
        args.grid_max_quantile,
    )
    alpha = derive_time_weights(
        grid,
        parse_float_list(args.time_weights),
        args.time_weighting,
    )

    censor_km = CensoringKM.fit(train_time, train_event)
    train_z, train_w, train_diag = construct_ipcw(
        train_time,
        train_event,
        grid,
        censor_km,
        args.min_censor_survival,
        args.small_g_policy,
        args.max_ipcw_weight,
    )
    test_z, test_w, test_diag = construct_ipcw(
        test_time,
        test_event,
        grid,
        censor_km,
        args.min_censor_survival,
        args.small_g_policy,
        args.max_ipcw_weight,
    )

    train_solver = solver_frame(train, feature_cols, train_z, train_w)
    test_solver = solver_frame(test, feature_cols, test_z, test_w)
    train_solver.to_csv(output_dir / "train_multihorizon.csv", index=False)
    test_solver.to_csv(output_dir / "test_multihorizon.csv", index=False)

    reference_columns: Dict[str, pd.Series] = {
        "source_index": train["__source_index"],
        "observed_time": train[args.time_col],
        "event": pd.Series(train_event),
    }
    if args.id_col and args.id_col in train.columns:
        reference_columns["id"] = train[args.id_col]
    pd.DataFrame(reference_columns).to_csv(output_dir / "train_reference.csv", index=False)

    reference_columns_test: Dict[str, pd.Series] = {
        "source_index": test["__source_index"],
        "observed_time": test[args.time_col],
        "event": pd.Series(test_event),
    }
    if args.id_col and args.id_col in test.columns:
        reference_columns_test["id"] = test[args.id_col]
    pd.DataFrame(reference_columns_test).to_csv(output_dir / "test_reference.csv", index=False)

    metadata = {
        "format_version": 1,
        "source_input": str(args.input.resolve()),
        "test_input": str(args.test_input.resolve()) if args.test_input else None,
        "time_column": args.time_col,
        "event_column": args.event_col,
        "id_column": args.id_col,
        "feature_columns_original": feature_cols,
        "feature_columns_solver": [f"x{index}" for index in range(len(feature_cols))],
        "feature_medians": medians,
        "n_train": int(len(train_solver)),
        "n_test": int(len(test_solver)),
        "seed": args.seed,
        "train_fraction": args.train_fraction if args.test_input is None else None,
        "time_grid": grid.tolist(),
        "time_weights": alpha.tolist(),
        "time_weighting": args.time_weighting,
        "ipcw": {
            "estimator": "marginal_kaplan_meier_on_training_split",
            "event_wins_ties": True,
            "minimum_censor_survival": args.min_censor_survival,
            "small_g_policy": args.small_g_policy,
            "max_ipcw_weight": args.max_ipcw_weight,
            "train_diagnostics": train_diag,
            "test_diagnostics": test_diag,
            "censoring_curve": censor_km.to_dict(),
        },
        "files": {
            "train": "train_multihorizon.csv",
            "test": "test_multihorizon.csv",
            "train_reference": "train_reference.csv",
            "test_reference": "test_reference.csv",
        },
    }
    write_json(output_dir / "metadata.json", metadata)

    print(f"prepared_dir={output_dir}")
    print(f"n_train={len(train_solver)}")
    print(f"n_test={len(test_solver)}")
    print(f"num_features={len(feature_cols)}")
    print(f"num_horizons={len(grid)}")
    print("time_grid=" + ",".join(f"{value:.17g}" for value in grid))
    print("time_weights=" + ",".join(f"{value:.17g}" for value in alpha))
    print(f"train_all_zero_weight_rows={int(np.sum(np.sum(train_w, axis=1) == 0.0))}")
    print(f"test_all_zero_weight_rows={int(np.sum(np.sum(test_w, axis=1) == 0.0))}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)

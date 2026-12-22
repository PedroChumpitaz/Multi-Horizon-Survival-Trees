#!/usr/bin/env python3
"""Shared utilities for the multi-horizon experimental pipeline."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


_INDEXED_RE = re.compile(r"^(.*?)(\d+)$")


def parse_float_list(raw: Optional[str]) -> List[float]:
    if raw is None or raw.strip() == "":
        return []
    out: List[float] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            raise ValueError(f"Empty numeric token in {raw!r}.")
        value = float(token)
        if not math.isfinite(value):
            raise ValueError(f"Non-finite value {token!r} in {raw!r}.")
        out.append(value)
    return out


def parse_str_list(raw: Optional[str]) -> List[str]:
    if raw is None or raw.strip() == "":
        return []
    return [token.strip() for token in raw.split(",") if token.strip()]


def indexed_columns(columns: Iterable[str], prefix: str) -> List[str]:
    pairs: List[Tuple[int, str]] = []
    for column in columns:
        match = _INDEXED_RE.match(str(column))
        if match and match.group(1) == prefix:
            pairs.append((int(match.group(2)), str(column)))
    pairs.sort()
    if pairs and [idx for idx, _ in pairs] != list(range(len(pairs))):
        raise ValueError(
            f"Columns with prefix {prefix!r} must be consecutively indexed from 0: "
            f"{[name for _, name in pairs]}"
        )
    return [name for _, name in pairs]


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(_json_safe(payload), handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return data


def parse_solver_output(text: str) -> Dict[str, Any]:
    """Parse the key=value lines printed by survtree.

    Values are kept as numbers/bools when unambiguous. Structured list fields are
    preserved as strings because the pipeline uses prediction CSVs as the source
    of fitted leaf values.
    """

    result: Dict[str, Any] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or "=" not in line:
            continue
        key, raw_value = line.split("=", 1)
        key = key.strip()
        raw_value = raw_value.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue
        lowered = raw_value.lower()
        if lowered == "true":
            value: Any = True
        elif lowered == "false":
            value = False
        elif lowered in {"nan", "+nan", "-nan"}:
            value = math.nan
        elif lowered in {"inf", "+inf", "infinity", "+infinity"}:
            value = math.inf
        elif lowered in {"-inf", "-infinity"}:
            value = -math.inf
        else:
            try:
                if re.fullmatch(r"[+-]?\d+", raw_value):
                    value = int(raw_value)
                else:
                    value = float(raw_value)
            except ValueError:
                value = raw_value
        result[key] = value
    return result


@dataclass(frozen=True)
class Depth2Tree:
    depth: int = 2

    root_feature: int = -1
    root_threshold: float = math.nan

    left_feature: int = -1
    left_threshold: float = math.nan

    right_feature: int = -1
    right_threshold: float = math.nan

    ll_feature: int = -1
    ll_threshold: float = math.nan

    lr_feature: int = -1
    lr_threshold: float = math.nan

    rl_feature: int = -1
    rl_threshold: float = math.nan

    rr_feature: int = -1
    rr_threshold: float = math.nan

    @classmethod
    def from_solver_fields(cls, fields: Mapping[str, Any]) -> "Depth2Tree":
        def integer(name: str, default: int = -1) -> int:
            value = fields.get(name, default)
            try:
                return int(value)
            except (TypeError, ValueError):
                return default

        def number(name: str) -> float:
            value = fields.get(name, math.nan)
            try:
                return float(value)
            except (TypeError, ValueError):
                return math.nan

        tree = cls(
            depth=integer("depth", 2),

            root_feature=integer("root_feature"),
            root_threshold=number("root_threshold"),

            left_feature=integer("left_child_feature"),
            left_threshold=number("left_child_threshold"),

            right_feature=integer("right_child_feature"),
            right_threshold=number("right_child_threshold"),

            ll_feature=integer("LL_feature"),
            ll_threshold=number("LL_threshold"),

            lr_feature=integer("LR_feature"),
            lr_threshold=number("LR_threshold"),

            rl_feature=integer("RL_feature"),
            rl_threshold=number("RL_threshold"),

            rr_feature=integer("RR_feature"),
            rr_threshold=number("RR_threshold"),
        )

        tree.validate()
        return tree

    def validate(self) -> None:
        if self.depth not in (2, 3):
            raise ValueError(f"Unsupported shallow-tree depth: {self.depth}")

        if self.root_feature < 0:
            return

        if not math.isfinite(self.root_threshold):
            raise ValueError(
                "Active root split has a non-finite threshold."
            )

        for feature, threshold, label in (
            (self.left_feature, self.left_threshold, "left"),
            (self.right_feature, self.right_threshold, "right"),
            (self.ll_feature, self.ll_threshold, "LL"),
            (self.lr_feature, self.lr_threshold, "LR"),
            (self.rl_feature, self.rl_threshold, "RL"),
            (self.rr_feature, self.rr_threshold, "RR"),
        ):
            if feature >= 0 and not math.isfinite(threshold):
                raise ValueError(
                    f"Active {label} split has a non-finite threshold."
                )

    def to_dict(self) -> Dict[str, Any]:
        def nullable(value: float) -> Optional[float]:
            return value if math.isfinite(value) else None

        return {
            "depth": self.depth,

            "root_feature": self.root_feature,
            "root_threshold": nullable(self.root_threshold),

            "left_feature": self.left_feature,
            "left_threshold": nullable(self.left_threshold),

            "right_feature": self.right_feature,
            "right_threshold": nullable(self.right_threshold),

            "ll_feature": self.ll_feature,
            "ll_threshold": nullable(self.ll_threshold),

            "lr_feature": self.lr_feature,
            "lr_threshold": nullable(self.lr_threshold),

            "rl_feature": self.rl_feature,
            "rl_threshold": nullable(self.rl_threshold),

            "rr_feature": self.rr_feature,
            "rr_threshold": nullable(self.rr_threshold),
        }

    @staticmethod
    def _split_mask(
        x: np.ndarray,
        rows: np.ndarray,
        feature: int,
        threshold: float,
        label: str,
    ) -> np.ndarray:
        p = x.shape[1]

        if feature < 0:
            raise ValueError(
                f"_split_mask called for inactive {label} split."
            )

        if feature >= p:
            raise ValueError(
                f"{label} feature {feature} is outside matrix width {p}."
            )

        return x[rows, feature] <= threshold

    def route(self, x: np.ndarray) -> np.ndarray:
        """Return the canonical C++ leaf codes for depth 2 or depth 3."""

        if x.ndim != 2:
            raise ValueError("x must be a two-dimensional matrix.")

        n, p = x.shape

        if self.root_feature < 0:
            return np.zeros(n, dtype=np.int64)

        if self.root_feature >= p:
            raise ValueError(
                f"Root feature {self.root_feature} "
                f"is outside matrix width {p}."
            )

        root_left = (
            x[:, self.root_feature] <= self.root_threshold
        )

        codes = np.empty(n, dtype=np.int64)

        if self.depth == 2:
            left_idx = np.flatnonzero(root_left)

            if self.left_feature >= 0:
                child_left = self._split_mask(
                    x,
                    left_idx,
                    self.left_feature,
                    self.left_threshold,
                    "left",
                )
                codes[left_idx] = np.where(child_left, 0, 1)
            else:
                codes[left_idx] = 0

            right_idx = np.flatnonzero(~root_left)

            if self.right_feature >= 0:
                child_left = self._split_mask(
                    x,
                    right_idx,
                    self.right_feature,
                    self.right_threshold,
                    "right",
                )
                codes[right_idx] = np.where(child_left, 2, 3)
            else:
                codes[right_idx] = 2

            return codes

        left_idx = np.flatnonzero(root_left)

        if self.left_feature < 0:
            codes[left_idx] = 0
        else:
            child_left = self._split_mask(
                x,
                left_idx,
                self.left_feature,
                self.left_threshold,
                "left",
            )

            ll_idx = left_idx[child_left]
            lr_idx = left_idx[~child_left]

            if self.ll_feature >= 0:
                go_left = self._split_mask(
                    x,
                    ll_idx,
                    self.ll_feature,
                    self.ll_threshold,
                    "LL",
                )
                codes[ll_idx] = np.where(go_left, 0, 1)
            else:
                codes[ll_idx] = 0

            if self.lr_feature >= 0:
                go_left = self._split_mask(
                    x,
                    lr_idx,
                    self.lr_feature,
                    self.lr_threshold,
                    "LR",
                )
                codes[lr_idx] = np.where(go_left, 2, 3)
            else:
                codes[lr_idx] = 2

        right_idx = np.flatnonzero(~root_left)

        if self.right_feature < 0:
            codes[right_idx] = 4
        else:
            child_left = self._split_mask(
                x,
                right_idx,
                self.right_feature,
                self.right_threshold,
                "right",
            )

            rl_idx = right_idx[child_left]
            rr_idx = right_idx[~child_left]

            if self.rl_feature >= 0:
                go_left = self._split_mask(
                    x,
                    rl_idx,
                    self.rl_feature,
                    self.rl_threshold,
                    "RL",
                )
                codes[rl_idx] = np.where(go_left, 4, 5)
            else:
                codes[rl_idx] = 4

            if self.rr_feature >= 0:
                go_left = self._split_mask(
                    x,
                    rr_idx,
                    self.rr_feature,
                    self.rr_threshold,
                    "RR",
                )
                codes[rr_idx] = np.where(go_left, 6, 7)
            else:
                codes[rr_idx] = 6

        return codes


def extract_leaf_curve_map(
    prediction_csv: Path,
    expected_k: int,
    scalar_column: Optional[str] = None,
    tolerance: float = 1e-10,
) -> Dict[int, np.ndarray]:
    frame = pd.read_csv(prediction_csv)
    if "leaf" not in frame.columns:
        raise ValueError(f"Missing leaf column in {prediction_csv}.")

    if scalar_column is not None:
        if scalar_column not in frame.columns:
            raise ValueError(
                f"Missing scalar prediction column {scalar_column!r} in {prediction_csv}."
            )
        pred_cols = [scalar_column]
    else:
        pred_cols = indexed_columns(frame.columns, "pred_s")
        if len(pred_cols) != expected_k:
            raise ValueError(
                f"Expected {expected_k} pred_s columns in {prediction_csv}, "
                f"found {pred_cols}."
            )

    out: Dict[int, np.ndarray] = {}
    for leaf_value, group in frame.groupby("leaf", sort=True):
        values = group[pred_cols].to_numpy(dtype=float)
        reference = values[0]
        if not np.allclose(values, reference[None, :], rtol=0.0, atol=tolerance):
            raise ValueError(
                f"Prediction CSV {prediction_csv} contains inconsistent fitted values "
                f"inside leaf {leaf_value}."
            )
        out[int(leaf_value)] = reference.copy()
    return out


def apply_leaf_curve_map(
    leaf_codes: np.ndarray,
    leaf_curve_map: Mapping[int, np.ndarray],
    k: int,
) -> np.ndarray:
    predictions = np.empty((leaf_codes.shape[0], k), dtype=float)
    for row, leaf in enumerate(leaf_codes.tolist()):
        curve = leaf_curve_map.get(int(leaf))
        if curve is None:
            raise ValueError(
                f"Tree routed row {row} to leaf {leaf}, but no fitted curve was stored."
            )
        if curve.shape != (k,):
            raise ValueError(f"Leaf {leaf} curve has shape {curve.shape}, expected {(k,)}.")
        predictions[row, :] = curve
    return predictions


def make_prediction_frame(
    source: pd.DataFrame,
    leaf_codes: Optional[np.ndarray],
    predictions: np.ndarray,
) -> pd.DataFrame:
    z_cols = indexed_columns(source.columns, "z")
    w_cols = indexed_columns(source.columns, "w")
    k = predictions.shape[1]
    if len(z_cols) != k or len(w_cols) != k:
        raise ValueError("Source frame does not contain the expected z/w horizon columns.")
    if len(source) != len(predictions):
        raise ValueError("Prediction row count does not match source frame.")

    payload: Dict[str, Any] = {"row": np.arange(len(source), dtype=int)}
    if leaf_codes is not None:
        payload["leaf"] = leaf_codes.astype(int)
    for horizon in range(k):
        payload[f"pred_s{horizon}"] = predictions[:, horizon]
    for horizon, column in enumerate(z_cols):
        payload[f"z{horizon}"] = source[column].to_numpy(dtype=float)
    for horizon, column in enumerate(w_cols):
        payload[f"w{horizon}"] = source[column].to_numpy(dtype=float)
    return pd.DataFrame(payload)


def evaluate_prediction_frame(
    frame: pd.DataFrame,
    alpha: Sequence[float],
    monotonic_tolerance: float = 1e-12,
) -> Dict[str, Any]:
    pred_cols = indexed_columns(frame.columns, "pred_s")
    z_cols = indexed_columns(frame.columns, "z")
    w_cols = indexed_columns(frame.columns, "w")
    k = len(pred_cols)
    if k == 0 or len(z_cols) != k or len(w_cols) != k:
        raise ValueError(
            "Prediction frame must contain matched pred_s0.., z0.., and w0.. columns."
        )
    alpha_array = np.asarray(alpha, dtype=float)
    if alpha_array.shape != (k,) or not np.all(np.isfinite(alpha_array)):
        raise ValueError(f"Expected {k} finite time weights, got {alpha}.")
    if np.any(alpha_array <= 0.0):
        raise ValueError("All time weights must be positive.")

    pred = frame[pred_cols].to_numpy(dtype=float)
    z = frame[z_cols].to_numpy(dtype=float)
    w = frame[w_cols].to_numpy(dtype=float)
    if not np.all(np.isfinite(pred)):
        raise ValueError("Predictions contain non-finite values.")
    if np.any(w < 0.0) or not np.all(np.isfinite(w)):
        raise ValueError("Weights must be finite and nonnegative.")

    squared = (z - pred) ** 2
    numerators = np.sum(w * squared, axis=0)
    masses = np.sum(w, axis=0)
    bs = np.divide(
        numerators,
        masses,
        out=np.full(k, np.nan, dtype=float),
        where=masses > 0.0,
    )
    alpha_norm = alpha_array / np.sum(alpha_array)
    valid = np.isfinite(bs)
    if not np.any(valid):
        ibs = math.nan
    else:
        valid_alpha = alpha_norm[valid]
        valid_alpha = valid_alpha / np.sum(valid_alpha)
        ibs = float(np.dot(valid_alpha, bs[valid]))

    raw_integrated_loss = float(np.dot(alpha_array, numerators))
    residual_numerators = np.sum(w * (z - pred), axis=0)
    calibration_signed = np.divide(
        residual_numerators,
        masses,
        out=np.full(k, np.nan, dtype=float),
        where=masses > 0.0,
    )
    calibration_abs = np.abs(calibration_signed)
    valid_cal = np.isfinite(calibration_abs)
    integrated_calibration_abs = (
        float(np.dot(alpha_norm[valid_cal] / np.sum(alpha_norm[valid_cal]), calibration_abs[valid_cal]))
        if np.any(valid_cal)
        else math.nan
    )

    if k <= 1:
        row_violation = np.zeros(len(frame), dtype=bool)
        max_violation = 0.0
    else:
        increments = pred[:, 1:] - pred[:, :-1]
        row_violation = np.any(increments > monotonic_tolerance, axis=1)
        max_violation = float(max(0.0, np.max(increments)))

    return {
        "n_rows": int(len(frame)),
        "num_horizons": int(k),
        "raw_integrated_weighted_brier_loss": raw_integrated_loss,
        "ibs_grid": ibs,
        "brier_by_horizon": [float(value) if math.isfinite(value) else None for value in bs],
        "weight_mass_by_horizon": [float(value) for value in masses],
        "calibration_signed_by_horizon": [
            float(value) if math.isfinite(value) else None for value in calibration_signed
        ],
        "calibration_abs_by_horizon": [
            float(value) if math.isfinite(value) else None for value in calibration_abs
        ],
        "integrated_calibration_abs": integrated_calibration_abs,
        "monotonic_violation_rows": int(np.sum(row_violation)),
        "monotonic_violation_rate": float(np.mean(row_violation)) if len(frame) else 0.0,
        "max_monotonic_violation": max_violation,
        "prediction_min": float(np.min(pred)) if pred.size else math.nan,
        "prediction_max": float(np.max(pred)) if pred.size else math.nan,
        "prediction_range_violation_rows": int(
            np.sum(np.any((pred < -monotonic_tolerance) | (pred > 1.0 + monotonic_tolerance), axis=1))
        ),
    }


def finite_or_none(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, np.floating):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value

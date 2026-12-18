#!/usr/bin/env python3
"""Evaluate all selection candidates against validation truth."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

DEFAULT_PROTOCOL = (
    ROOT / "configs" / "simulation.json"
)
DEFAULT_EVALUATOR = (
    ROOT / "scripts" / "sim/oracle.py"
)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def load_evaluator(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "oracle_evaluator",
        path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Could not load evaluator: {path}"
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_bool(value: Any) -> bool:
    if isinstance(value, str):
        normalized = value.strip().lower()

        if normalized in {
            "true",
            "1",
            "yes",
        }:
            return True

        if normalized in {
            "false",
            "0",
            "no",
        }:
            return False

        raise ValueError(
            f"Invalid Boolean value: {value!r}"
        )

    if pd.isna(value):
        raise ValueError(
            "Boolean value cannot be missing."
        )

    return bool(value)


def candidate_model_lambda(
    run_dir: Path,
    method: str,
) -> float:
    model_path = (
        run_dir / "models.json"
        if method == "independent"
        else run_dir / "model.json"
    )

    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    payload = read_json(model_path)

    recorded_method = str(
        payload.get("method", "")
    )

    if recorded_method != method:
        raise ValueError(
            f"Candidate method mismatch in "
            f"{model_path}: {recorded_method!r}"
        )

    return float(payload["lambda"])


def locate_candidate_run_dir(
    validation_dir: Path,
    method: str,
    lambda_value: float,
) -> Path:
    selection_root = (
        validation_dir / "selection_runs"
    )

    matches: list[Path] = []

    for candidate in sorted(
        selection_root.glob(
            f"lambda_*/{method}"
        )
    ):
        if not candidate.is_dir():
            continue

        recorded_lambda = (
            candidate_model_lambda(
                candidate,
                method,
            )
        )

        if math.isclose(
            recorded_lambda,
            lambda_value,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            matches.append(
                candidate.resolve()
            )

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one candidate directory "
            f"for method={method!r}, "
            f"lambda={lambda_value:.17g}; "
            f"found {len(matches)}"
        )

    return matches[0]


def validate_identity_chain(
    dataset_dir: Path,
    validation_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    observed = pd.read_csv(
        dataset_dir / "observed.csv"
    )
    oracle = pd.read_csv(
        dataset_dir / "oracle.csv"
    )
    validation_raw = pd.read_csv(
        validation_dir
        / "splits"
        / "validation_raw.csv"
    )
    reference = pd.read_csv(
        validation_dir
        / "selection_prepared"
        / "test_reference.csv"
    )
    manifest = read_json(
        validation_dir
        / "splits"
        / "split_manifest.json"
    )

    original_indices = np.asarray(
        manifest[
            "source_row_indices"
        ]["validation"],
        dtype=int,
    )

    expected_validation = observed.iloc[
        original_indices
    ].reset_index(drop=True)

    if len(validation_raw) != len(
        expected_validation
    ):
        raise ValueError(
            "Manifest and validation_raw row "
            "counts differ."
        )

    if len(reference) != len(validation_raw):
        raise ValueError(
            "Prepared reference and validation_raw "
            "row counts differ."
        )

    for column in validation_raw.columns:
        left = validation_raw[
            column
        ].to_numpy()
        right = expected_validation[
            column
        ].to_numpy()

        if np.issubdtype(
            left.dtype,
            np.number,
        ):
            equal = np.allclose(
                left.astype(float),
                right.astype(float),
                rtol=0.0,
                atol=1e-13,
            )
        else:
            equal = np.array_equal(
                left,
                right,
            )

        if not equal:
            raise ValueError(
                "Manifest-to-validation mismatch "
                f"for column {column!r}."
            )

    local_rows = np.arange(
        len(reference),
        dtype=int,
    )

    if not np.array_equal(
        reference[
            "source_index"
        ].to_numpy(dtype=int),
        local_rows,
    ):
        raise ValueError(
            "Selection reference source_index is "
            "not the local validation-row sequence."
        )

    if not np.array_equal(
        reference["id"].to_numpy(dtype=int),
        validation_raw[
            "pid"
        ].to_numpy(dtype=int),
    ):
        raise ValueError(
            "Selection reference IDs differ from "
            "validation_raw pid."
        )

    if not np.allclose(
        reference[
            "observed_time"
        ].to_numpy(dtype=float),
        validation_raw[
            "time"
        ].to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-13,
    ):
        raise ValueError(
            "Selection reference times differ from "
            "validation_raw."
        )

    if not np.array_equal(
        reference[
            "event"
        ].to_numpy(dtype=int),
        validation_raw[
            "event"
        ].to_numpy(dtype=int),
    ):
        raise ValueError(
            "Selection reference events differ from "
            "validation_raw."
        )

    oracle_by_pid = oracle.set_index(
        "pid",
        verify_integrity=True,
    )
    validation_ids = reference[
        "id"
    ].to_numpy(dtype=int)

    missing_ids = sorted(
        set(validation_ids)
        - set(oracle_by_pid.index)
    )

    if missing_ids:
        raise ValueError(
            f"Oracle lacks validation IDs: "
            f"{missing_ids[:10]}"
        )

    oracle_validation = oracle_by_pid.loc[
        validation_ids
    ].reset_index()

    if not np.array_equal(
        oracle_validation[
            "pid"
        ].to_numpy(dtype=int),
        validation_ids,
    ):
        raise ValueError(
            "Oracle join changed validation order."
        )

    return validation_raw, oracle_validation


def analyze(
    replicate_dir: Path,
    protocol_path: Path,
    evaluator_path: Path,
    output_path: Path | None,
) -> pd.DataFrame:
    replicate_dir = replicate_dir.resolve()
    protocol_path = protocol_path.resolve()
    evaluator_path = evaluator_path.resolve()

    dataset_dir = replicate_dir / "dataset"
    validation_dir = replicate_dir / "validation"

    evaluator = load_evaluator(
        evaluator_path
    )
    protocol = read_json(protocol_path)
    dataset_metadata = read_json(
        dataset_dir / "metadata.json"
    )
    prepared_metadata = read_json(
        validation_dir
        / "selection_prepared"
        / "metadata.json"
    )

    validation_raw, oracle_validation = (
        validate_identity_chain(
            dataset_dir,
            validation_dir,
        )
    )

    print(
        "selection_oracle_identity_chain: "
        "PASS"
    )

    selection = pd.read_csv(
        validation_dir
        / "selection_summary.csv"
    )

    required_selection_columns = {
        "method",
        "lambda",
        "selected",
        "num_splits",
        "validation_ibs",
        "runtime_ms",
        "gpu_memory_bytes",
        "global_optimality_certified",
        "run_dir",
    }

    missing_columns = (
        required_selection_columns
        - set(selection.columns)
    )

    if missing_columns:
        raise ValueError(
            "Selection summary lacks columns: "
            f"{sorted(missing_columns)}"
        )

    time_grid = np.asarray(
        prepared_metadata["time_grid"],
        dtype=float,
    )
    dataset_grid = np.asarray(
        dataset_metadata["time_grid"],
        dtype=float,
    )

    if not np.array_equal(
        time_grid,
        dataset_grid,
    ):
        raise ValueError(
            "Dataset and selection time grids differ."
        )

    time_weights = np.asarray(
        prepared_metadata["time_weights"],
        dtype=float,
    )

    if (
        len(time_weights) != len(time_grid)
        or not np.all(np.isfinite(time_weights))
        or np.any(time_weights < 0.0)
        or float(time_weights.sum()) <= 0.0
    ):
        raise ValueError(
            "Invalid selection time weights."
        )

    time_weights = (
        time_weights
        / float(time_weights.sum())
    )

    truth_columns = [
        str(value)
        for value in dataset_metadata[
            "true_survival_columns"
        ]
    ]

    if len(truth_columns) != len(time_grid):
        raise ValueError(
            "Truth-column count differs from "
            "the time grid."
        )

    oracle_survival = oracle_validation[
        truth_columns
    ].to_numpy(dtype=float)

    feature_columns = [
        str(value)
        for value in prepared_metadata[
            "feature_columns_solver"
        ]
    ]

    validation_features = validation_raw[
        feature_columns
    ].to_numpy(dtype=float)

    scenario = str(
        dataset_metadata["truth"]["scenario"]
    )

    (
        true_labels,
        true_roots,
        early_indices,
        late_indices,
    ) = evaluator.active_truth(
        protocol,
        scenario,
        oracle_validation,
        feature_columns,
        len(time_grid),
    )

    rows: list[dict[str, Any]] = []

    for source in selection.to_dict(
        orient="records"
    ):
        method = str(source["method"])
        lambda_value = float(
            source["lambda"]
        )
        run_dir = locate_candidate_run_dir(
            validation_dir,
            method,
            lambda_value,
        )
        run_relative = run_dir.relative_to(
            validation_dir
        )

        predictions_path = (
            run_dir / "test_predictions.csv"
        )

        if not predictions_path.is_file():
            raise FileNotFoundError(
                predictions_path
            )

        predictions = pd.read_csv(
            predictions_path
        )

        if len(predictions) != len(
            validation_raw
        ):
            raise ValueError(
                f"{method} lambda={lambda_value}: "
                "prediction row count mismatch."
            )

        expected_rows = np.arange(
            len(validation_raw),
            dtype=int,
        )

        if not np.array_equal(
            predictions[
                "row"
            ].to_numpy(dtype=int),
            expected_rows,
        ):
            raise ValueError(
                f"{method} lambda={lambda_value}: "
                "prediction row ordering is invalid."
            )

        prediction_columns = [
            f"pred_s{index}"
            for index in range(len(time_grid))
        ]

        missing_predictions = [
            column
            for column in prediction_columns
            if column not in predictions.columns
        ]

        if missing_predictions:
            raise ValueError(
                f"{method} lambda={lambda_value}: "
                "missing prediction columns "
                f"{missing_predictions}"
            )

        estimated_survival = predictions[
            prediction_columns
        ].to_numpy(dtype=float)

        if (
            not np.all(
                np.isfinite(estimated_survival)
            )
            or np.any(
                estimated_survival < -1e-12
            )
            or np.any(
                estimated_survival > 1.0 + 1e-12
            )
        ):
            raise ValueError(
                f"{method} lambda={lambda_value}: "
                "invalid survival predictions."
            )

        errors = (
            estimated_survival
            - oracle_survival
        )
        horizon_mse = np.mean(
            errors**2,
            axis=0,
        )
        horizon_mae = np.mean(
            np.abs(errors),
            axis=0,
        )

        trees = evaluator.load_method_trees(
            method,
            run_dir,
            len(time_grid),
        )

        estimated_labels = np.empty(
            (
                len(validation_raw),
                len(time_grid),
            ),
            dtype=int,
        )
        estimated_roots = np.empty(
            len(time_grid),
            dtype=int,
        )

        for horizon, tree in enumerate(trees):
            estimated_labels[
                :,
                horizon,
            ] = evaluator.route_tree(
                validation_features,
                tree,
            )
            estimated_roots[horizon] = int(
                tree["root_feature"]
            )

        if (
            method != "independent"
            and "leaf" in predictions.columns
        ):
            serialized_agreement = (
                evaluator.rand_index(
                    predictions[
                        "leaf"
                    ].to_numpy(dtype=int),
                    estimated_labels[:, 0],
                )
            )

            if not math.isclose(
                serialized_agreement,
                1.0,
                rel_tol=0.0,
                abs_tol=1e-15,
            ):
                raise ValueError(
                    f"{method} lambda={lambda_value}: "
                    "serialized leaf partition differs "
                    "from tree routing."
                )

        horizon_agreement = np.asarray(
            [
                evaluator.rand_index(
                    estimated_labels[:, horizon],
                    true_labels[:, horizon],
                )
                for horizon in range(
                    len(time_grid)
                )
            ],
            dtype=float,
        )

        root_recovered = (
            estimated_roots == true_roots
        ).astype(float)

        rows.append(
            {
                "method": method,
                "lambda": lambda_value,
                "selected": parse_bool(
                    source["selected"]
                ),
                "num_splits": int(
                    source["num_splits"]
                ),
                "validation_ibs": float(
                    source["validation_ibs"]
                ),
                "validation_oracle_ise": float(
                    np.dot(
                        time_weights,
                        horizon_mse,
                    )
                ),
                "validation_oracle_iae": float(
                    np.dot(
                        time_weights,
                        horizon_mae,
                    )
                ),
                "partition_agreement": (
                    evaluator
                    .normalized_weighted_mean(
                        horizon_agreement,
                        time_weights,
                    )
                ),
                "early_partition_agreement": (
                    evaluator
                    .normalized_weighted_mean(
                        horizon_agreement,
                        time_weights,
                        early_indices,
                    )
                ),
                "late_partition_agreement": (
                    evaluator
                    .normalized_weighted_mean(
                        horizon_agreement,
                        time_weights,
                        late_indices,
                    )
                ),
                "root_feature_recovery": (
                    evaluator
                    .normalized_weighted_mean(
                        root_recovered,
                        time_weights,
                    )
                ),
                "runtime_ms": float(
                    source["runtime_ms"]
                ),
                "gpu_memory_bytes": int(
                    source["gpu_memory_bytes"]
                ),
                "globally_certified": parse_bool(
                    source[
                        "global_optimality_certified"
                    ]
                ),
                "run_dir_relative": str(
                    run_relative
                ),
            }
        )

    trajectory = pd.DataFrame(rows)
    trajectory.sort_values(
        ["method", "lambda"],
        inplace=True,
    )
    trajectory.reset_index(
        drop=True,
        inplace=True,
    )

    trajectory[
        "validation_ibs_rank"
    ] = trajectory.groupby(
        "method"
    )["validation_ibs"].rank(
        method="min",
        ascending=True,
    )

    trajectory[
        "oracle_ise_rank"
    ] = trajectory.groupby(
        "method"
    )["validation_oracle_ise"].rank(
        method="min",
        ascending=True,
    )

    trajectory[
        "oracle_ise_regret"
    ] = (
        trajectory["validation_oracle_ise"]
        - trajectory.groupby(
            "method"
        )["validation_oracle_ise"].transform(
            "min"
        )
    )

    if output_path is None:
        output_path = (
            replicate_dir
            / "selection_oracle_trajectory.csv"
        )
    else:
        output_path = output_path.resolve()

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    trajectory.to_csv(
        output_path,
        index=False,
    )

    expected_methods = {
        str(value)
        for value in protocol[
            "pipeline"
        ]["methods"]
    }
    expected_lambdas = {
        float(value)
        for value in protocol[
            "pipeline"
        ]["lambda_values"]
    }

    if len(trajectory) != (
        len(expected_methods)
        * len(expected_lambdas)
    ):
        raise ValueError(
            "Unexpected number of candidate rows."
        )

    if set(trajectory["method"]) != (
        expected_methods
    ):
        raise ValueError(
            "Candidate methods differ from protocol."
        )

    if set(
        trajectory["lambda"].astype(float)
    ) != expected_lambdas:
        raise ValueError(
            "Candidate lambda grid differs from "
            "the simulation protocol."
        )

    if not trajectory[
        "globally_certified"
    ].all():
        raise ValueError(
            "At least one candidate lacks a global "
            "optimality certificate."
        )

    selected_counts = trajectory.groupby(
        "method"
    )["selected"].sum()

    if not selected_counts.eq(1).all():
        raise ValueError(
            "Each method must have exactly one "
            "selected candidate."
        )

    print(
        "selection_oracle_all_candidates: "
        "PASS"
    )
    print(
        f"selection_oracle_trajectory="
        f"{output_path}"
    )

    print()
    print("===== COMPLETE TRAJECTORY =====")

    print(
        trajectory[
            [
                "method",
                "lambda",
                "selected",
                "num_splits",
                "validation_ibs",
                "validation_oracle_ise",
                "validation_oracle_iae",
                "partition_agreement",
                "root_feature_recovery",
                "oracle_ise_regret",
            ]
        ].to_string(
            index=False,
            float_format=(
                lambda value: f"{value:.10g}"
            ),
        )
    )

    print()
    print(
        "===== SELECTED VERSUS ORACLE-BEST ====="
    )

    for method, group in trajectory.groupby(
        "method",
        sort=True,
    ):
        selected_row = group.loc[
            group["selected"]
        ].iloc[0]

        oracle_minimum = float(
            group[
                "validation_oracle_ise"
            ].min()
        )

        oracle_best = group.loc[
            np.isclose(
                group[
                    "validation_oracle_ise"
                ],
                oracle_minimum,
                rtol=0.0,
                atol=1e-12,
            )
        ]

        nonconstant = group.loc[
            group["num_splits"] > 0
        ].sort_values(
            [
                "validation_oracle_ise",
                "lambda",
            ]
        )

        print()
        print(method)
        print(
            "  selected:"
            f" lambda={selected_row['lambda']:.12g}"
            f" splits="
            f"{int(selected_row['num_splits'])}"
            f" val_ibs="
            f"{selected_row['validation_ibs']:.12g}"
            f" oracle_ise="
            f"{selected_row['validation_oracle_ise']:.12g}"
        )
        print(
            "  oracle-best lambdas:",
            oracle_best["lambda"].tolist(),
        )
        print(
            "  oracle-best ISE:",
            f"{oracle_minimum:.12g}",
        )
        print(
            "  selected oracle regret:",
            f"{selected_row['oracle_ise_regret']:.12g}",
        )

        if not nonconstant.empty:
            row = nonconstant.iloc[0]

            print(
                "  best nonconstant:"
                f" lambda={row['lambda']:.12g}"
                f" splits={int(row['num_splits'])}"
                f" val_ibs="
                f"{row['validation_ibs']:.12g}"
                f" oracle_ise="
                f"{row['validation_oracle_ise']:.12g}"
            )

    print()
    print(
        "selection_oracle_trajectory: "
        "PASS"
    )

    return trajectory


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate all selection "
            "candidates against validation truth."
        )
    )
    parser.add_argument(
        "--replicate-dir",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=DEFAULT_PROTOCOL,
    )
    parser.add_argument(
        "--evaluator",
        type=Path,
        default=DEFAULT_EVALUATOR,
    )
    parser.add_argument(
        "--output",
        type=Path,
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()

    analyze(
        replicate_dir=args.replicate_dir,
        protocol_path=args.protocol,
        evaluator_path=args.evaluator,
        output_path=args.output,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

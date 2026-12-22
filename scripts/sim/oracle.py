#!/usr/bin/env python3
"""Evaluate predictions against known survival truth."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = (
    ROOT / "configs" / "simulation.json"
)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(path)

    return path


def prepare_output_directory(
    path: Path,
    overwrite: bool,
) -> None:
    if path.exists():
        if not path.is_dir():
            raise FileExistsError(
                f"Output path is not a directory: {path}"
            )

        if any(path.iterdir()):
            if not overwrite:
                raise FileExistsError(
                    f"Output directory is not empty: {path}"
                )

            shutil.rmtree(path)
        else:
            path.rmdir()

    path.mkdir(parents=True, exist_ok=False)


def route_tree(
    features: np.ndarray,
    tree: dict[str, Any],
) -> np.ndarray:
    """Route observations through a possibly pruned depth-2 tree.

    The solver represents an absent split with feature index -1.
    Canonical labels 0/1 are used below the left branch and 2/3
    below the right branch. Label values are immaterial for Rand
    agreement; only partition co-membership is used.
    """

    if features.ndim != 2:
        raise ValueError(
            "Feature matrix must be two-dimensional."
        )

    required = (
        "root_feature",
        "root_threshold",
        "left_feature",
        "left_threshold",
        "right_feature",
        "right_threshold",
    )

    missing = [
        key
        for key in required
        if key not in tree
    ]

    if missing:
        raise ValueError(
            f"Tree lacks fields: {missing}"
        )

    def feature_index(key: str) -> int:
        value = int(tree[key])

        if value < -1:
            raise ValueError(
                f"Tree feature index is invalid: {value}"
            )

        if value >= features.shape[1]:
            raise ValueError(
                f"Tree feature index is out of range: {value}"
            )

        return value

    root_feature = feature_index(
        "root_feature"
    )
    left_feature = feature_index(
        "left_feature"
    )
    right_feature = feature_index(
        "right_feature"
    )

    if root_feature == -1:
        if (
            left_feature != -1
            or right_feature != -1
        ):
            raise ValueError(
                "A rootless tree cannot contain "
                "child splits."
            )

        return np.zeros(
            len(features),
            dtype=np.int64,
        )

    root_left = (
        features[:, root_feature]
        <= float(tree["root_threshold"])
    )

    leaves = np.where(
        root_left,
        0,
        2,
    ).astype(np.int64)

    if left_feature != -1:
        left_left = (
            features[:, left_feature]
            <= float(tree["left_threshold"])
        )

        leaves[
            root_left & left_left
        ] = 0
        leaves[
            root_left & ~left_left
        ] = 1

    if right_feature != -1:
        right_left = (
            features[:, right_feature]
            <= float(tree["right_threshold"])
        )

        leaves[
            ~root_left & right_left
        ] = 2
        leaves[
            ~root_left & ~right_left
        ] = 3

    return leaves


def choose_two(count: int) -> int:
    return count * (count - 1) // 2


def rand_index(
    first: Sequence[int],
    second: Sequence[int],
) -> float:
    a = np.asarray(first)
    b = np.asarray(second)

    if a.ndim != 1 or b.ndim != 1:
        raise ValueError(
            "Partition labels must be one-dimensional."
        )

    if len(a) != len(b):
        raise ValueError(
            "Partition label lengths differ."
        )

    if len(a) < 2:
        return 1.0

    total_pairs = choose_two(len(a))

    _, a_inverse = np.unique(
        a,
        return_inverse=True,
    )
    _, b_inverse = np.unique(
        b,
        return_inverse=True,
    )

    same_a = sum(
        choose_two(int(count))
        for count in np.bincount(a_inverse)
    )
    same_b = sum(
        choose_two(int(count))
        for count in np.bincount(b_inverse)
    )

    contingency: dict[tuple[int, int], int] = {}

    for left, right in zip(
        a_inverse,
        b_inverse,
    ):
        key = (int(left), int(right))
        contingency[key] = (
            contingency.get(key, 0) + 1
        )

    same_both = sum(
        choose_two(count)
        for count in contingency.values()
    )
    different_both = (
        total_pairs
        - same_a
        - same_b
        + same_both
    )

    return (
        same_both + different_both
    ) / total_pairs


def normalized_weighted_mean(
    values: np.ndarray,
    weights: np.ndarray,
    indices: Sequence[int] | None = None,
) -> float:
    if indices is None:
        selected_values = values
        selected_weights = weights
    else:
        index_array = np.asarray(
            list(indices),
            dtype=int,
        )
        selected_values = values[index_array]
        selected_weights = weights[index_array]

    denominator = float(
        np.sum(selected_weights)
    )

    if denominator <= 0.0:
        raise ValueError(
            "Selected time weights have zero mass."
        )

    return float(
        np.dot(
            selected_values,
            selected_weights,
        )
        / denominator
    )


def locate_run_dir(
    validation_dir: Path,
    method: str,
) -> Path:
    method_root = (
        validation_dir
        / "final_runs"
        / method
    )

    candidates = sorted(
        path
        for path in method_root.glob(
            f"lambda_*/{method}"
        )
        if path.is_dir()
    )

    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one final run for {method}, "
            f"found {len(candidates)}"
        )

    return candidates[0]


def load_method_trees(
    method: str,
    run_dir: Path,
    num_horizons: int,
) -> list[dict[str, Any]]:
    if method == "independent":
        payload = read_json(
            require_file(
                run_dir / "models.json"
            )
        )
        horizon_models = payload.get(
            "horizon_models"
        )

        if not isinstance(horizon_models, list):
            raise ValueError(
                "Independent model lacks horizon_models."
            )

        if len(horizon_models) != num_horizons:
            raise ValueError(
                "Independent horizon-model count "
                "does not match the time grid."
            )

        ordered: list[
            dict[str, Any] | None
        ] = [None] * num_horizons

        for model in horizon_models:
            index = int(
                model["horizon_index"]
            )

            if not 0 <= index < num_horizons:
                raise ValueError(
                    f"Invalid horizon index: {index}"
                )

            if ordered[index] is not None:
                raise ValueError(
                    f"Duplicate horizon index: {index}"
                )

            ordered[index] = model["tree"]

        if any(tree is None for tree in ordered):
            raise ValueError(
                "Independent horizon models are incomplete."
            )

        return [
            tree
            for tree in ordered
            if tree is not None
        ]

    payload = read_json(
        require_file(
            run_dir / "model.json"
        )
    )
    tree = payload.get("tree")

    if not isinstance(tree, dict):
        raise ValueError(
            f"{method} model lacks a tree."
        )

    return [
        tree
        for _ in range(num_horizons)
    ]


def validate_identity_chain(
    dataset_dir: Path,
    validation_dir: Path,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    observed = pd.read_csv(
        require_file(
            dataset_dir / "observed.csv"
        )
    )
    oracle = pd.read_csv(
        require_file(
            dataset_dir / "oracle.csv"
        )
    )
    test_raw = pd.read_csv(
        require_file(
            validation_dir
            / "splits"
            / "test_raw.csv"
        )
    )
    test_reference = pd.read_csv(
        require_file(
            validation_dir
            / "final_prepared"
            / "test_reference.csv"
        )
    )
    manifest = read_json(
        require_file(
            validation_dir
            / "splits"
            / "split_manifest.json"
        )
    )

    required_reference = {
        "source_index",
        "observed_time",
        "event",
        "id",
    }
    missing_reference = (
        required_reference
        - set(test_reference.columns)
    )

    if missing_reference:
        raise ValueError(
            "test_reference lacks columns: "
            f"{sorted(missing_reference)}"
        )

    original_indices = np.asarray(
        manifest["source_row_indices"]["test"],
        dtype=int,
    )

    if (
        np.any(original_indices < 0)
        or np.any(original_indices >= len(observed))
    ):
        raise ValueError(
            "Split manifest contains invalid source rows."
        )

    expected_test = observed.iloc[
        original_indices
    ].reset_index(drop=True)

    if len(expected_test) != len(test_raw):
        raise ValueError(
            "Manifest and test_raw row counts differ."
        )

    for column in ("pid", "time", "event"):
        if column not in test_raw.columns:
            raise ValueError(
                f"test_raw lacks {column!r}."
            )

        left = test_raw[column].to_numpy()
        right = expected_test[column].to_numpy()

        if np.issubdtype(
            left.dtype,
            np.number,
        ):
            equal = np.allclose(
                left.astype(float),
                right.astype(float),
                rtol=0.0,
                atol=1e-14,
            )
        else:
            equal = np.array_equal(
                left,
                right,
            )

        if not equal:
            raise ValueError(
                f"Manifest-to-test_raw mismatch: {column}"
            )

    local_rows = np.arange(
        len(test_reference),
        dtype=int,
    )

    if not np.array_equal(
        test_reference[
            "source_index"
        ].to_numpy(dtype=int),
        local_rows,
    ):
        raise ValueError(
            "test_reference.source_index is not "
            "the local test-row sequence."
        )

    if not np.array_equal(
        test_reference["id"].to_numpy(dtype=int),
        test_raw["pid"].to_numpy(dtype=int),
    ):
        raise ValueError(
            "test_reference.id differs from test_raw.pid."
        )

    if test_reference["id"].duplicated().any():
        raise ValueError(
            "Test identifiers are not unique."
        )

    if not np.allclose(
        test_reference[
            "observed_time"
        ].to_numpy(dtype=float),
        test_raw["time"].to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-14,
    ):
        raise ValueError(
            "test_reference observed times differ "
            "from test_raw."
        )

    if not np.array_equal(
        test_reference[
            "event"
        ].to_numpy(dtype=int),
        test_raw["event"].to_numpy(dtype=int),
    ):
        raise ValueError(
            "test_reference events differ from test_raw."
        )

    if "pid" not in oracle.columns:
        raise ValueError(
            "oracle.csv lacks pid."
        )

    oracle_by_pid = oracle.set_index(
        "pid",
        verify_integrity=True,
    )
    ids = test_reference[
        "id"
    ].to_numpy(dtype=int)

    missing_ids = sorted(
        set(ids)
        - set(
            oracle_by_pid.index.to_numpy(
                dtype=int
            )
        )
    )

    if missing_ids:
        raise ValueError(
            f"Oracle lacks test IDs: {missing_ids[:10]}"
        )

    oracle_test = oracle_by_pid.loc[
        ids
    ].reset_index()

    if not np.array_equal(
        oracle_test["pid"].to_numpy(dtype=int),
        ids,
    ):
        raise ValueError(
            "Oracle join changed test ordering."
        )

    return (
        test_raw,
        test_reference,
        oracle_test,
    )


def active_truth(
    protocol: dict[str, Any],
    scenario: str,
    oracle_test: pd.DataFrame,
    feature_columns: list[str],
    num_horizons: int,
) -> tuple[np.ndarray, np.ndarray, list[int], list[int]]:
    definitions = protocol[
        "scenario_definitions"
    ]
    trees = protocol["trees"]

    name_to_index = {
        name: index
        for index, name in enumerate(
            feature_columns
        )
    }

    shared_root_name = trees[
        "shared_tree"
    ]["root_feature"]
    late_root_name = trees[
        "late_tree"
    ]["root_feature"]

    if shared_root_name not in name_to_index:
        raise ValueError(
            "Shared truth root is not a solver feature."
        )

    if late_root_name not in name_to_index:
        raise ValueError(
            "Late truth root is not a solver feature."
        )

    shared_root = name_to_index[
        shared_root_name
    ]
    late_root = name_to_index[
        late_root_name
    ]

    shared_leaf = oracle_test[
        "shared_leaf"
    ].to_numpy(dtype=int)

    true_labels = np.repeat(
        shared_leaf[:, None],
        num_horizons,
        axis=1,
    )
    true_roots = np.full(
        num_horizons,
        shared_root,
        dtype=int,
    )

    s3 = definitions["S3"]
    early_indices = [
        int(value)
        for value in s3[
            "early_interval_indices"
        ]
    ]
    late_indices = [
        int(value)
        for value in s3[
            "late_interval_indices"
        ]
    ]

    if (
        sorted(early_indices + late_indices)
        != list(range(num_horizons))
    ):
        raise ValueError(
            "Early/late truth intervals do not "
            "cover the time grid."
        )

    if scenario == "S3":
        late_leaf = oracle_test[
            "late_leaf"
        ].to_numpy(dtype=int)

        if np.any(late_leaf < 0):
            raise ValueError(
                "S3 oracle contains invalid late leaves."
            )

        true_labels[:, late_indices] = (
            late_leaf[:, None]
        )
        true_roots[late_indices] = late_root

    elif scenario not in {"S1", "S2"}:
        raise ValueError(
            f"Unknown scenario: {scenario}"
        )

    return (
        true_labels,
        true_roots,
        early_indices,
        late_indices,
    )


def evaluate_method(
    method: str,
    run_dir: Path,
    test_features: np.ndarray,
    oracle_survival: np.ndarray,
    true_labels: np.ndarray,
    true_roots: np.ndarray,
    time_weights: np.ndarray,
    early_indices: list[int],
    late_indices: list[int],
) -> tuple[dict[str, Any], dict[str, Any]]:
    num_subjects, num_horizons = (
        oracle_survival.shape
    )

    predictions = pd.read_csv(
        require_file(
            run_dir / "test_predictions.csv"
        )
    )

    if len(predictions) != num_subjects:
        raise ValueError(
            f"{method}: prediction row count mismatch."
        )

    expected_rows = np.arange(
        num_subjects,
        dtype=int,
    )

    if "row" not in predictions.columns:
        raise ValueError(
            f"{method}: predictions lack row."
        )

    if not np.array_equal(
        predictions["row"].to_numpy(dtype=int),
        expected_rows,
    ):
        raise ValueError(
            f"{method}: prediction row order is invalid."
        )

    prediction_columns = [
        f"pred_s{index}"
        for index in range(num_horizons)
    ]

    missing_predictions = [
        column
        for column in prediction_columns
        if column not in predictions.columns
    ]

    if missing_predictions:
        raise ValueError(
            f"{method}: missing prediction columns "
            f"{missing_predictions}"
        )

    estimated_survival = predictions[
        prediction_columns
    ].to_numpy(dtype=float)

    if (
        not np.all(
            np.isfinite(estimated_survival)
        )
        or np.any(estimated_survival < -1e-12)
        or np.any(estimated_survival > 1.0 + 1e-12)
    ):
        raise ValueError(
            f"{method}: invalid survival predictions."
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

    trees = load_method_trees(
        method,
        run_dir,
        num_horizons,
    )

    estimated_labels = np.empty(
        (num_subjects, num_horizons),
        dtype=int,
    )
    estimated_roots = np.empty(
        num_horizons,
        dtype=int,
    )

    for horizon, tree in enumerate(trees):
        estimated_labels[:, horizon] = (
            route_tree(
                test_features,
                tree,
            )
        )
        estimated_roots[horizon] = int(
            tree["root_feature"]
        )

    if (
        method != "independent"
        and "leaf" in predictions.columns
    ):
        serialized_leaf = predictions[
            "leaf"
        ].to_numpy(dtype=int)

        serialized_agreement = rand_index(
            serialized_leaf,
            estimated_labels[:, 0],
        )

        if not math.isclose(
            serialized_agreement,
            1.0,
            rel_tol=0.0,
            abs_tol=1e-15,
        ):
            raise ValueError(
                f"{method}: serialized leaf partition "
                "does not match tree routing."
            )

    horizon_agreement = np.asarray(
        [
            rand_index(
                estimated_labels[:, horizon],
                true_labels[:, horizon],
            )
            for horizon in range(num_horizons)
        ],
        dtype=float,
    )
    root_recovered = (
        estimated_roots == true_roots
    ).astype(float)

    metrics: dict[str, Any] = {
        "oracle_ise": float(
            np.dot(
                time_weights,
                horizon_mse,
            )
        ),
        "oracle_iae": float(
            np.dot(
                time_weights,
                horizon_mae,
            )
        ),
        "shared_partition_pairwise_agreement": (
            normalized_weighted_mean(
                horizon_agreement,
                time_weights,
            )
        ),
        "early_partition_agreement": (
            normalized_weighted_mean(
                horizon_agreement,
                time_weights,
                early_indices,
            )
        ),
        "late_partition_agreement": (
            normalized_weighted_mean(
                horizon_agreement,
                time_weights,
                late_indices,
            )
        ),
        "root_feature_recovery": (
            normalized_weighted_mean(
                root_recovered,
                time_weights,
            )
        ),
    }

    for horizon in range(num_horizons):
        metrics[
            f"oracle_mse_s{horizon}"
        ] = float(horizon_mse[horizon])
        metrics[
            f"oracle_mae_s{horizon}"
        ] = float(horizon_mae[horizon])
        metrics[
            f"partition_agreement_s{horizon}"
        ] = float(
            horizon_agreement[horizon]
        )
        metrics[
            f"root_feature_recovered_s{horizon}"
        ] = float(
            root_recovered[horizon]
        )

    details = {
        "oracle_ise": metrics["oracle_ise"],
        "oracle_iae": metrics["oracle_iae"],
        "horizon_mse": [
            float(value)
            for value in horizon_mse
        ],
        "horizon_mae": [
            float(value)
            for value in horizon_mae
        ],
        "partition_agreement": [
            float(value)
            for value in horizon_agreement
        ],
        "estimated_root_features": [
            int(value)
            for value in estimated_roots
        ],
        "true_root_features": [
            int(value)
            for value in true_roots
        ],
        "root_feature_recovered": [
            float(value)
            for value in root_recovered
        ],
        "summary": {
            key: value
            for key, value in metrics.items()
            if "_s" not in key
        },
    }

    return metrics, details


def evaluate(
    protocol_path: Path,
    dataset_dir: Path,
    validation_dir: Path,
    output_dir: Path,
    overwrite: bool,
) -> pd.DataFrame:
    protocol_path = protocol_path.resolve()
    dataset_dir = dataset_dir.resolve()
    validation_dir = validation_dir.resolve()
    output_dir = output_dir.resolve()

    protocol = read_json(
        require_file(protocol_path)
    )
    dataset_metadata = read_json(
        require_file(
            dataset_dir / "metadata.json"
        )
    )
    prepared_metadata = read_json(
        require_file(
            validation_dir
            / "final_prepared"
            / "metadata.json"
        )
    )

    protocol_sha = sha256_file(protocol_path)
    recorded_sha = dataset_metadata[
        "protocol"
    ]["sha256"]

    if recorded_sha != protocol_sha:
        raise ValueError(
            "Dataset protocol checksum differs "
            "from the evaluator protocol."
        )

    if prepared_metadata.get(
        "id_column"
    ) != "pid":
        raise ValueError(
            "Final prepared data must preserve pid."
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
            "Dataset and validation time grids differ."
        )

    time_weights = np.asarray(
        prepared_metadata["time_weights"],
        dtype=float,
    )

    if (
        len(time_weights) != len(time_grid)
        or not np.all(np.isfinite(time_weights))
        or np.any(time_weights < 0.0)
        or float(np.sum(time_weights)) <= 0.0
    ):
        raise ValueError(
            "Invalid validation time weights."
        )

    time_weights = (
        time_weights
        / float(np.sum(time_weights))
    )

    (
        test_raw,
        test_reference,
        oracle_test,
    ) = validate_identity_chain(
        dataset_dir,
        validation_dir,
    )

    feature_columns = [
        str(value)
        for value in prepared_metadata[
            "feature_columns_solver"
        ]
    ]

    missing_features = [
        column
        for column in feature_columns
        if column not in test_raw.columns
    ]

    if missing_features:
        raise ValueError(
            f"test_raw lacks features: {missing_features}"
        )

    test_features = test_raw[
        feature_columns
    ].to_numpy(dtype=float)

    true_columns = [
        str(value)
        for value in dataset_metadata[
            "true_survival_columns"
        ]
    ]

    if len(true_columns) != len(time_grid):
        raise ValueError(
            "True-survival column count differs "
            "from the time grid."
        )

    missing_truth = [
        column
        for column in true_columns
        if column not in oracle_test.columns
    ]

    if missing_truth:
        raise ValueError(
            f"oracle.csv lacks truth columns: {missing_truth}"
        )

    oracle_survival = oracle_test[
        true_columns
    ].to_numpy(dtype=float)

    if (
        not np.all(np.isfinite(oracle_survival))
        or np.any(oracle_survival <= 0.0)
        or np.any(oracle_survival > 1.0)
        or np.any(
            np.diff(
                oracle_survival,
                axis=1,
            )
            > 1e-14
        )
    ):
        raise ValueError(
            "Oracle survival values are invalid."
        )

    scenario = str(
        dataset_metadata["truth"]["scenario"]
    )

    (
        true_labels,
        true_roots,
        early_indices,
        late_indices,
    ) = active_truth(
        protocol,
        scenario,
        oracle_test,
        feature_columns,
        len(time_grid),
    )

    final_summary = pd.read_csv(
        require_file(
            validation_dir / "final_summary.csv"
        )
    )

    expected_methods = protocol[
        "pipeline"
    ]["methods"]

    if set(final_summary["method"]) != set(
        expected_methods
    ):
        raise ValueError(
            "Final summary methods differ from "
            "the protocol."
        )

    rows: list[dict[str, Any]] = []
    method_details: dict[str, Any] = {}

    for method in expected_methods:
        source_rows = final_summary.loc[
            final_summary["method"] == method
        ]

        if len(source_rows) != 1:
            raise ValueError(
                f"Expected one final-summary row for {method}."
            )

        run_dir = locate_run_dir(
            validation_dir,
            method,
        )
        metrics, details = evaluate_method(
            method=method,
            run_dir=run_dir,
            test_features=test_features,
            oracle_survival=oracle_survival,
            true_labels=true_labels,
            true_roots=true_roots,
            time_weights=time_weights,
            early_indices=early_indices,
            late_indices=late_indices,
        )

        run_dir_relative = str(
            run_dir.relative_to(validation_dir)
        )

        row = source_rows.iloc[
            0
        ].to_dict()

        row.pop("run_dir", None)
        row["run_dir_relative"] = run_dir_relative
        row.update(metrics)
        rows.append(row)

        details["run_dir_relative"] = run_dir_relative
        method_details[method] = details

        print(
            f"method={method} "
            f"oracle_ise={metrics['oracle_ise']:.12g} "
            f"oracle_iae={metrics['oracle_iae']:.12g} "
            "partition_agreement="
            f"{metrics['shared_partition_pairwise_agreement']:.12g} "
            "root_recovery="
            f"{metrics['root_feature_recovery']:.12g}"
        )

    summary = pd.DataFrame(rows)
    summary.sort_values(
        "method",
        inplace=True,
    )
    summary.reset_index(
        drop=True,
        inplace=True,
    )

    prepare_output_directory(
        output_dir,
        overwrite,
    )

    summary_path = (
        output_dir / "oracle_summary.csv"
    )
    summary.to_csv(
        summary_path,
        index=False,
    )

    evaluation = {
        "format_version": 1,
        "dataset_id": dataset_metadata[
            "dataset_id"
        ],
        "scenario": scenario,
        "signal_level": dataset_metadata[
            "truth"
        ]["signal_level"],
        "sample_size": int(
            dataset_metadata["sample_size"]
        ),
        "censoring_target": float(
            dataset_metadata[
                "censoring"
            ]["target"]
        ),
        "realized_censoring_rate": float(
            dataset_metadata[
                "censoring"
            ]["realized_rate"]
        ),
        "seed": int(dataset_metadata["seed"]),
        "n_test": int(len(test_reference)),
        "time_grid": [
            float(value)
            for value in time_grid
        ],
        "time_weights": [
            float(value)
            for value in time_weights
        ],
        "identity_mapping": {
            "prediction_row": (
                "local final-test row 0..n_test-1"
            ),
            "test_reference_id": "original pid",
            "oracle_key": "pid",
        },
        "protocol_sha256": protocol_sha,
        "methods": method_details,
    }

    write_json(
        output_dir / "oracle_metrics.json",
        evaluation,
    )

    print(f"oracle_summary={summary_path}")
    print(
        "oracle_metrics="
        f"{output_dir / 'oracle_metrics.json'}"
    )

    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate final predictions "
            "against known survival truth."
        )
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=DEFAULT_PROTOCOL,
    )
    parser.add_argument(
        "--dataset-dir",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--validation-dir",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()

    evaluate(
        protocol_path=args.protocol,
        dataset_dir=args.dataset_dir,
        validation_dir=args.validation_dir,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)

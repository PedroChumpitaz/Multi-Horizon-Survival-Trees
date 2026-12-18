#!/usr/bin/env python3
"""Generate one deterministic known-truth survival dataset."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any, Iterable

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
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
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


def interval_widths(
    horizons: Iterable[float],
) -> np.ndarray:
    values = np.asarray(
        list(horizons),
        dtype=float,
    )

    widths = np.diff(
        np.concatenate(([0.0], values))
    )

    if (
        values.ndim != 1
        or len(values) == 0
        or not np.all(np.isfinite(values))
        or not np.all(widths > 0.0)
    ):
        raise ValueError(
            "Protocol horizons must be finite and "
            "strictly increasing."
        )

    return widths


def design_cells(
    protocol: dict[str, Any],
) -> list[dict[str, Any]]:
    design = protocol["design"]

    if design["cell_order"] != [
        "scenario",
        "sample_size",
        "censoring_target",
        "signal_level",
    ]:
        raise ValueError(
            "Unsupported cell ordering."
        )

    cells: list[dict[str, Any]] = []

    for (
        scenario,
        sample_size,
        censoring_target,
        signal_level,
    ) in itertools.product(
        design["scenarios"],
        design["sample_sizes"],
        design["censoring_targets"],
        design["signal_levels"],
    ):
        cells.append(
            {
                "scenario": str(scenario),
                "sample_size": int(sample_size),
                "censoring_target": float(
                    censoring_target
                ),
                "signal_level": str(signal_level),
            }
        )

    if len(cells) != int(design["num_cells"]):
        raise ValueError(
            "Protocol cell count does not match "
            "the Cartesian design."
        )

    return cells


def resolve_cell(
    protocol: dict[str, Any],
    scenario: str,
    sample_size: int,
    censoring_target: float,
    signal_level: str,
) -> tuple[int, dict[str, Any]]:
    for cell_index, cell in enumerate(
        design_cells(protocol)
    ):
        if (
            cell["scenario"] == scenario
            and cell["sample_size"] == sample_size
            and math.isclose(
                cell["censoring_target"],
                censoring_target,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
            and cell["signal_level"] == signal_level
        ):
            return cell_index, cell

    raise ValueError(
        "Requested combination is not a "
        "prespecified cell."
    )


def derive_seed(
    protocol: dict[str, Any],
    stage: str,
    cell_index: int,
    replicate_index: int,
) -> int:
    design = protocol["design"]
    repetitions = design["repetitions"]

    if stage not in repetitions:
        raise ValueError(
            f"Unknown simulation stage: {stage!r}"
        )

    maximum = int(repetitions[stage])

    if not 1 <= replicate_index <= maximum:
        raise ValueError(
            f"replicate_index={replicate_index} "
            f"is outside 1..{maximum} for stage={stage}"
        )

    namespace = int(
        design["seed_namespaces"][stage]
    )

    return (
        namespace
        + int(cell_index) * 1000
        + int(replicate_index)
    )


def route_tree(
    features: np.ndarray,
    feature_names: list[str],
    tree: dict[str, Any],
) -> np.ndarray:
    name_to_index = {
        name: index
        for index, name in enumerate(feature_names)
    }

    required = [
        tree["root_feature"],
        tree["left_child_feature"],
        tree["right_child_feature"],
    ]

    missing = [
        name
        for name in required
        if name not in name_to_index
    ]

    if missing:
        raise ValueError(
            f"Tree references unknown features: {missing}"
        )

    root_feature = name_to_index[
        tree["root_feature"]
    ]
    left_feature = name_to_index[
        tree["left_child_feature"]
    ]
    right_feature = name_to_index[
        tree["right_child_feature"]
    ]

    root_left = (
        features[:, root_feature]
        <= float(tree["root_threshold"])
    )
    child_left = (
        features[:, left_feature]
        <= float(tree["left_child_threshold"])
    )
    child_right = (
        features[:, right_feature]
        <= float(tree["right_child_threshold"])
    )

    leaves = np.empty(
        len(features),
        dtype=np.int64,
    )

    leaves[root_left & child_left] = 0
    leaves[root_left & ~child_left] = 1
    leaves[~root_left & child_right] = 2
    leaves[~root_left & ~child_right] = 3

    return leaves


def subject_hazards(
    protocol: dict[str, Any],
    scenario: str,
    signal_level: str,
    features: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    feature_names = [
        str(value)
        for value in protocol["features"]["names"]
    ]
    baseline = np.asarray(
        protocol["time"]["baseline_hazard_rates"],
        dtype=float,
    )
    baseline_tail = float(
        protocol["time"]["tail_hazard_rate"]
    )
    scale = float(
        protocol["signal"]["log_hazard_scales"][
            signal_level
        ]
    )

    trees = protocol["trees"]
    definitions = protocol[
        "scenario_definitions"
    ]
    definition = definitions[scenario]

    shared_leaf = route_tree(
        features,
        feature_names,
        trees["shared_tree"],
    )

    late_leaf = np.full(
        len(features),
        -1,
        dtype=np.int64,
    )

    if scenario == "S1":
        scores = np.asarray(
            definition["leaf_scores"],
            dtype=float,
        )[shared_leaf]

        multiplier = np.exp(scale * scores)
        rates = (
            baseline[None, :]
            * multiplier[:, None]
        )
        tail_rates = baseline_tail * multiplier
        path_id = shared_leaf.copy()

    elif scenario == "S2":
        score_matrix = np.asarray(
            definition["interval_leaf_scores"],
            dtype=float,
        )

        scores = score_matrix[:, shared_leaf].T

        rates = (
            baseline[None, :]
            * np.exp(scale * scores)
        )
        tail_rates = (
            baseline_tail
            * np.exp(scale * scores[:, -1])
        )
        path_id = shared_leaf.copy()

    elif scenario == "S3":
        late_leaf = route_tree(
            features,
            feature_names,
            trees["late_tree"],
        )

        early_scores = np.asarray(
            definition["early_leaf_scores"],
            dtype=float,
        )
        late_scores = np.asarray(
            definition["late_leaf_scores"],
            dtype=float,
        )

        scores = np.empty(
            (len(features), len(baseline)),
            dtype=float,
        )

        for interval in definition[
            "early_interval_indices"
        ]:
            scores[:, int(interval)] = (
                early_scores[shared_leaf]
            )

        for interval in definition[
            "late_interval_indices"
        ]:
            scores[:, int(interval)] = (
                late_scores[late_leaf]
            )

        rates = (
            baseline[None, :]
            * np.exp(scale * scores)
        )
        tail_rates = (
            baseline_tail
            * np.exp(scale * late_scores[late_leaf])
        )
        path_id = shared_leaf * 4 + late_leaf

    else:
        raise ValueError(
            f"Unknown scenario: {scenario!r}"
        )

    if (
        rates.shape
        != (len(features), len(baseline))
        or not np.all(np.isfinite(rates))
        or not np.all(rates > 0.0)
        or not np.all(np.isfinite(tail_rates))
        or not np.all(tail_rates > 0.0)
    ):
        raise RuntimeError(
            "Generated hazard rates are invalid."
        )

    return (
        rates,
        tail_rates,
        shared_leaf,
        late_leaf,
        path_id,
    )


def hazard_path_templates(
    protocol: dict[str, Any],
    scenario: str,
    signal_level: str,
) -> list[tuple[np.ndarray, float]]:
    baseline = np.asarray(
        protocol["time"]["baseline_hazard_rates"],
        dtype=float,
    )
    baseline_tail = float(
        protocol["time"]["tail_hazard_rate"]
    )
    scale = float(
        protocol["signal"]["log_hazard_scales"][
            signal_level
        ]
    )
    definition = protocol[
        "scenario_definitions"
    ][scenario]

    paths: list[tuple[np.ndarray, float]] = []

    if scenario == "S1":
        for score in definition["leaf_scores"]:
            multiplier = math.exp(
                scale * float(score)
            )
            paths.append(
                (
                    baseline * multiplier,
                    baseline_tail * multiplier,
                )
            )

    elif scenario == "S2":
        matrix = np.asarray(
            definition["interval_leaf_scores"],
            dtype=float,
        )

        for leaf in range(4):
            scores = matrix[:, leaf]
            paths.append(
                (
                    baseline
                    * np.exp(scale * scores),
                    baseline_tail
                    * math.exp(
                        scale * float(scores[-1])
                    ),
                )
            )

    elif scenario == "S3":
        early_scores = np.asarray(
            definition["early_leaf_scores"],
            dtype=float,
        )
        late_scores = np.asarray(
            definition["late_leaf_scores"],
            dtype=float,
        )
        early_indices = {
            int(value)
            for value in definition[
                "early_interval_indices"
            ]
        }

        for early_leaf, late_leaf in itertools.product(
            range(4),
            repeat=2,
        ):
            scores = np.empty(
                len(baseline),
                dtype=float,
            )

            for interval in range(len(baseline)):
                if interval in early_indices:
                    scores[interval] = (
                        early_scores[early_leaf]
                    )
                else:
                    scores[interval] = (
                        late_scores[late_leaf]
                    )

            paths.append(
                (
                    baseline
                    * np.exp(scale * scores),
                    baseline_tail
                    * math.exp(
                        scale
                        * float(
                            late_scores[late_leaf]
                        )
                    ),
                )
            )

    else:
        raise ValueError(
            f"Unknown scenario: {scenario!r}"
        )

    return paths


def event_time_laplace(
    gamma: float,
    rates: np.ndarray,
    widths: np.ndarray,
    tail_rate: float,
) -> float:
    elapsed = 0.0
    survival = 1.0
    value = 0.0

    for rate, width in zip(rates, widths):
        denominator = float(rate) + gamma

        value += (
            survival
            * float(rate)
            * math.exp(-gamma * elapsed)
            * (
                1.0
                - math.exp(
                    -denominator * float(width)
                )
            )
            / denominator
        )

        survival *= math.exp(
            -float(rate) * float(width)
        )
        elapsed += float(width)

    value += (
        survival
        * float(tail_rate)
        * math.exp(-gamma * elapsed)
        / (float(tail_rate) + gamma)
    )

    return value


def censoring_probability(
    gamma: float,
    paths: list[tuple[np.ndarray, float]],
    widths: np.ndarray,
) -> float:
    laplace = sum(
        event_time_laplace(
            gamma,
            rates,
            widths,
            tail_rate,
        )
        for rates, tail_rate in paths
    ) / len(paths)

    return 1.0 - laplace


def calibrate_censoring_rate(
    target: float,
    paths: list[tuple[np.ndarray, float]],
    widths: np.ndarray,
    rate_tolerance: float,
) -> tuple[float, float]:
    if not 0.0 < target < 1.0:
        raise ValueError(
            "Censoring target must lie in (0, 1)."
        )

    lower = 0.0
    upper = 1.0

    while (
        censoring_probability(
            upper,
            paths,
            widths,
        )
        < target
    ):
        upper *= 2.0

        if upper > 1e8:
            raise RuntimeError(
                "Could not bracket censoring rate."
            )

    for _ in range(300):
        midpoint = 0.5 * (lower + upper)
        probability = censoring_probability(
            midpoint,
            paths,
            widths,
        )

        if probability < target:
            lower = midpoint
        else:
            upper = midpoint

        if upper - lower <= rate_tolerance:
            break

    gamma = 0.5 * (lower + upper)
    achieved = censoring_probability(
        gamma,
        paths,
        widths,
    )

    return gamma, achieved


def sample_event_times(
    rng: np.random.Generator,
    rates: np.ndarray,
    widths: np.ndarray,
    tail_rates: np.ndarray,
) -> np.ndarray:
    cumulative_hazard_draw = rng.exponential(
        scale=1.0,
        size=len(rates),
    )
    remaining = cumulative_hazard_draw.copy()
    event_times = np.empty(
        len(rates),
        dtype=float,
    )
    active = np.ones(
        len(rates),
        dtype=bool,
    )
    elapsed = 0.0

    for interval, width in enumerate(widths):
        interval_rates = rates[:, interval]
        capacity = interval_rates * float(width)
        hit = active & (remaining <= capacity)

        event_times[hit] = (
            elapsed
            + remaining[hit] / interval_rates[hit]
        )

        miss = active & ~hit
        remaining[miss] -= capacity[miss]
        active[hit] = False
        elapsed += float(width)

    event_times[active] = (
        elapsed
        + remaining[active] / tail_rates[active]
    )

    if (
        not np.all(np.isfinite(event_times))
        or not np.all(event_times >= 0.0)
    ):
        raise RuntimeError(
            "Generated event times are invalid."
        )

    return event_times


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


def generate_dataset(
    protocol_path: Path,
    output_dir: Path,
    scenario: str,
    sample_size: int,
    censoring_target: float,
    signal_level: str,
    stage: str,
    replicate_index: int,
    overwrite: bool,
) -> dict[str, Any]:
    protocol_path = protocol_path.resolve()
    protocol = read_json(protocol_path)

    cell_index, cell = resolve_cell(
        protocol,
        scenario,
        sample_size,
        censoring_target,
        signal_level,
    )

    seed = derive_seed(
        protocol,
        stage,
        cell_index,
        replicate_index,
    )

    prepare_output_directory(
        output_dir,
        overwrite,
    )

    rng = np.random.Generator(
        np.random.PCG64(seed)
    )

    feature_names = [
        str(value)
        for value in protocol["features"]["names"]
    ]
    horizons = np.asarray(
        protocol["time"]["horizons"],
        dtype=float,
    )
    widths = interval_widths(horizons)

    features = rng.uniform(
        0.0,
        1.0,
        size=(sample_size, len(feature_names)),
    )

    (
        rates,
        tail_rates,
        shared_leaf,
        late_leaf,
        path_id,
    ) = subject_hazards(
        protocol,
        scenario,
        signal_level,
        features,
    )

    cumulative_hazard = np.cumsum(
        rates * widths[None, :],
        axis=1,
    )
    true_survival = np.exp(-cumulative_hazard)

    paths = hazard_path_templates(
        protocol,
        scenario,
        signal_level,
    )
    censoring = protocol["censoring"]

    censor_rate, expected_censoring = (
        calibrate_censoring_rate(
            censoring_target,
            paths,
            widths,
            float(
                censoring[
                    "rate_bisection_tolerance"
                ]
            ),
        )
    )

    probability_tolerance = float(
        censoring[
            "target_probability_tolerance"
        ]
    )

    if (
        abs(
            expected_censoring
            - censoring_target
        )
        > probability_tolerance
    ):
        raise RuntimeError(
            "Censoring calibration failed: "
            f"target={censoring_target}, "
            f"achieved={expected_censoring}"
        )

    event_time = sample_event_times(
        rng,
        rates,
        widths,
        tail_rates,
    )
    censor_time = rng.exponential(
        scale=1.0 / censor_rate,
        size=sample_size,
    )

    event = (
        event_time <= censor_time
    ).astype(np.int64)
    observed_time = np.minimum(
        event_time,
        censor_time,
    )

    pid = np.arange(
        1,
        sample_size + 1,
        dtype=np.int64,
    )

    observed_payload: dict[str, Any] = {
        "pid": pid,
    }

    for index, name in enumerate(feature_names):
        observed_payload[name] = features[:, index]

    observed_payload["time"] = observed_time
    observed_payload["event"] = event

    observed = pd.DataFrame(observed_payload)

    oracle_payload: dict[str, Any] = {
        "pid": pid,
        "event_time": event_time,
        "censor_time": censor_time,
        "shared_leaf": shared_leaf,
        "late_leaf": late_leaf,
        "path_id": path_id,
    }

    true_columns: list[str] = []

    for horizon_index in range(len(horizons)):
        column = f"true_s{horizon_index}"
        true_columns.append(column)
        oracle_payload[column] = (
            true_survival[:, horizon_index]
        )

    oracle = pd.DataFrame(oracle_payload)

    observed_path = output_dir / "observed.csv"
    oracle_path = output_dir / "oracle.csv"

    observed.to_csv(
        observed_path,
        index=False,
        float_format="%.17g",
    )
    oracle.to_csv(
        oracle_path,
        index=False,
        float_format="%.17g",
    )

    unique_paths, path_counts = np.unique(
        path_id,
        return_counts=True,
    )

    realized_censoring = float(
        np.mean(event == 0)
    )

    dataset_id = (
        f"{scenario}"
        f"_n{sample_size}"
        f"_c{int(round(100 * censoring_target)):02d}"
        f"_{signal_level}"
        f"_{stage}"
        f"_r{replicate_index:03d}"
    )

    metadata: dict[str, Any] = {
        "format_version": 1,
        "benchmark_name": protocol[
            "benchmark_name"
        ],
        "protocol": {
            "file": "configs/"
            "simulation.json",
            "sha256": sha256_file(protocol_path),
            "status": protocol["status"],
        },
        "dataset_id": dataset_id,
        "stage": stage,
        "cell_index": cell_index,
        "replicate_index": replicate_index,
        "seed": seed,
        "cell": cell,
        "rng": {
            "library": "numpy",
            "generator": "Generator",
            "bit_generator": "PCG64",
        },
        "sample_size": sample_size,
        "feature_columns": feature_names,
        "time_column": "time",
        "event_column": "event",
        "id_column": "pid",
        "time_grid": [
            float(value)
            for value in horizons
        ],
        "true_survival_columns": true_columns,
        "event_time_distribution": protocol[
            "time"
        ]["event_time_distribution"],
        "censoring": {
            "distribution": censoring[
                "distribution"
            ],
            "calibration": censoring[
                "calibration"
            ],
            "target": censoring_target,
            "calibrated_rate": censor_rate,
            "expected_probability": (
                expected_censoring
            ),
            "realized_rate": realized_censoring,
            "num_events": int(event.sum()),
            "num_censored": int(
                sample_size - event.sum()
            ),
            "event_wins_ties": bool(
                censoring["event_wins_ties"]
            ),
        },
        "truth": {
            "scenario": scenario,
            "signal_level": signal_level,
            "num_hazard_paths": len(paths),
            "sample_path_counts": {
                str(int(path)): int(count)
                for path, count in zip(
                    unique_paths,
                    path_counts,
                )
            },
            "oracle_contains_latent_times": True,
        },
        "files": {
            "observed": "observed.csv",
            "oracle": "oracle.csv",
        },
        "sha256": {
            "observed": sha256_file(
                observed_path
            ),
            "oracle": sha256_file(
                oracle_path
            ),
        },
    }

    write_json(
        output_dir / "metadata.json",
        metadata,
    )

    print(f"dataset_id={dataset_id}")
    print(f"output_dir={output_dir}")
    print(f"cell_index={cell_index}")
    print(f"seed={seed}")
    print(f"sample_size={sample_size}")
    print(
        "censoring_target="
        f"{censoring_target:.17g}"
    )
    print(
        "censoring_expected="
        f"{expected_censoring:.17g}"
    )
    print(
        "censoring_realized="
        f"{realized_censoring:.17g}"
    )
    print(f"num_events={int(event.sum())}")
    print(
        "num_censored="
        f"{int(sample_size - event.sum())}"
    )

    return metadata


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate one deterministic "
            "known-truth survival dataset."
        )
    )

    parser.add_argument(
        "--protocol",
        type=Path,
        default=DEFAULT_PROTOCOL,
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--scenario",
        required=True,
    )
    parser.add_argument(
        "--sample-size",
        required=True,
        type=int,
    )
    parser.add_argument(
        "--censoring-target",
        required=True,
        type=float,
    )
    parser.add_argument(
        "--signal-level",
        required=True,
    )
    parser.add_argument(
        "--stage",
        required=True,
    )
    parser.add_argument(
        "--replicate-index",
        required=True,
        type=int,
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    return parser


def main() -> int:
    args = build_parser().parse_args()

    generate_dataset(
        protocol_path=args.protocol,
        output_dir=args.output_dir.resolve(),
        scenario=args.scenario,
        sample_size=args.sample_size,
        censoring_target=args.censoring_target,
        signal_level=args.signal_level,
        stage=args.stage,
        replicate_index=args.replicate_index,
        overwrite=args.overwrite,
    )

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)

#!/usr/bin/env python3
"""Run one complete known-truth simulation replicate."""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent

DEFAULT_PROTOCOL = (
    ROOT / "configs" / "simulation.json"
)
DEFAULT_CONFIRMATORY_FREEZE = (
    ROOT / "configs" / "simulation_checks.json"
)
DEFAULT_GENERATOR = SCRIPT_DIR / "generate.py"
DEFAULT_VALIDATION = SCRIPT_DIR.parent / "core/validate.py"
DEFAULT_EVALUATOR = SCRIPT_DIR / "oracle.py"
DEFAULT_SELECTION_ANALYZER = (
    SCRIPT_DIR
    / "selection.py"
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


def format_number(value: float | int) -> str:
    return f"{float(value):.17g}"


def comma_numbers(values: Iterable[float | int]) -> str:
    return ",".join(
        format_number(value)
        for value in values
    )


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


def portable_path(path: Path) -> str:
    resolved = path.resolve()

    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return resolved.name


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


def sanitize_text(
    text: str,
    replacements: list[tuple[str, str]],
) -> str:
    result = text

    for original, replacement in sorted(
        replacements,
        key=lambda item: len(item[0]),
        reverse=True,
    ):
        if original:
            result = result.replace(
                original,
                replacement,
            )

    return result


def run_logged(
    command: list[str],
    log_path: Path,
    replacements: list[tuple[str, str]],
    verbose: bool,
) -> None:
    completed = subprocess.run(
        command,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    command_text = " ".join(
        shlex.quote(token)
        for token in command
    )
    payload = (
        "$ "
        + command_text
        + "\n"
        + completed.stdout
    )
    payload = sanitize_text(
        payload,
        replacements,
    )

    log_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    log_path.write_text(
        payload,
        encoding="utf-8",
    )

    if verbose and completed.stdout:
        print(
            completed.stdout,
            end=(
                ""
                if completed.stdout.endswith("\n")
                else "\n"
            ),
        )

    if completed.returncode != 0:
        raise RuntimeError(
            f"Command failed with exit code "
            f"{completed.returncode}; see {log_path}"
        )


def assert_relative_strings(value: Any) -> None:
    if isinstance(value, dict):
        for child in value.values():
            assert_relative_strings(child)
        return

    if isinstance(value, list):
        for child in value:
            assert_relative_strings(child)
        return

    if isinstance(value, str):
        if Path(value).is_absolute():
            raise ValueError(
                "Portable metadata contains an "
                f"absolute path: {value}"
            )


def validate_confirmatory_freeze(
    protocol: dict[str, Any],
    protocol_path: Path,
) -> None:
    freeze_path = DEFAULT_CONFIRMATORY_FREEZE

    if not freeze_path.is_file():
        raise FileNotFoundError(
            "Confirmatory freeze is missing: "
            f"{freeze_path}"
        )

    freeze = read_json(freeze_path)

    if freeze.get("status") != "confirmatory_frozen":
        raise ValueError(
            "Confirmatory freeze status is invalid."
        )

    if (
        freeze.get(
            "confirmatory_execution_authorized"
        )
        is not True
    ):
        raise ValueError(
            "Confirmatory execution is not authorized."
        )

    source = freeze.get("source_protocol", {})
    expected_hash = str(
        source.get("sha256", "")
    )
    observed_hash = sha256_file(
        protocol_path
    )

    if observed_hash != expected_hash:
        raise ValueError(
            "Protocol SHA-256 differs from the "
            "confirmatory freeze."
        )

    decisions = freeze.get(
        "frozen_decisions",
        {}
    )
    design = protocol["design"]
    pipeline = protocol["pipeline"]

    observed_grid = [
        float(value)
        for value
        in pipeline["lambda_values"]
    ]
    frozen_grid = [
        float(value)
        for value
        in decisions["lambda_grid"]
    ]

    if observed_grid != frozen_grid:
        raise ValueError(
            "Lambda grid differs from the "
            "confirmatory freeze."
        )

    if list(pipeline["methods"]) != list(
        decisions["methods"]
    ):
        raise ValueError(
            "Methods differ from the "
            "confirmatory freeze."
        )

    if str(pipeline["backend"]) != str(
        decisions["backend"]
    ):
        raise ValueError(
            "Backend differs from the "
            "confirmatory freeze."
        )

    if int(
        design["repetitions"]["confirmatory"]
    ) != int(
        decisions[
            "confirmatory_repetitions_per_cell"
        ]
    ):
        raise ValueError(
            "Confirmatory repetitions differ from "
            "the freeze."
        )

    if int(
        design["seed_namespaces"]["confirmatory"]
    ) != int(
        decisions[
            "confirmatory_seed_namespace"
        ]
    ):
        raise ValueError(
            "Confirmatory seed namespace differs "
            "from the freeze."
        )


def validate_stage(
    protocol: dict[str, Any],
    protocol_path: Path,
    stage: str,
    replicate_index: int,
) -> None:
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

    if stage == "confirmatory":
        validate_confirmatory_freeze(
            protocol,
            protocol_path,
        )


def build_validation_command(
    protocol: dict[str, Any],
    validation_script: Path,
    solver: Path,
    dataset_dir: Path,
    validation_dir: Path,
    seed: int,
    sample_size: int,
    verbose: bool,
) -> list[str]:
    features = protocol["features"]
    time = protocol["time"]
    pipeline = protocol["pipeline"]

    leaf_mapping = pipeline[
        "min_samples_leaf_by_sample_size"
    ]
    sample_key = str(sample_size)

    if sample_key not in leaf_mapping:
        raise ValueError(
            "No min_samples_leaf value is "
            f"prespecified for n={sample_size}"
        )

    command = [
        sys.executable,
        str(validation_script),
        "--input",
        str(dataset_dir / "observed.csv"),
        "--solver",
        str(solver),
        "--output-dir",
        str(validation_dir),
        "--time-col",
        str(features["time_column"]),
        "--event-col",
        str(features["event_column"]),
        "--id-col",
        str(features["id_column"]),
        "--feature-cols",
        ",".join(
            str(value)
            for value in features["names"]
        ),
        "--time-grid",
        comma_numbers(time["horizons"]),
        "--time-weighting",
        str(time["time_weighting"]),
        "--train-fraction",
        format_number(
            pipeline["train_fraction"]
        ),
        "--validation-fraction",
        format_number(
            pipeline["validation_fraction"]
        ),
        "--seed",
        str(seed),
        "--lambda-values",
        comma_numbers(
            pipeline["lambda_values"]
        ),
        "--methods",
        ",".join(
            str(value)
            for value in pipeline["methods"]
        ),
        "--missing-policy",
        "error",
        "--small-g-policy",
        str(pipeline["small_g_policy"]),
        "--min-censor-survival",
        format_number(
            pipeline["minimum_censor_survival"]
        ),
        "--max-ipcw-weight",
        format_number(
            pipeline["max_ipcw_weight"]
        ),
        "--depth",
        str(pipeline["depth"]),
        "--backend",
        str(pipeline["backend"]),
        "--min-samples-leaf",
        str(leaf_mapping[sample_key]),
        "--min-weight-leaf",
        format_number(
            pipeline["min_weight_leaf"]
        ),
        "--selection-tolerance",
        format_number(
            pipeline["selection_tolerance"]
        ),
        "--final-lambda-scaling",
        str(pipeline["final_lambda_scaling"]),
        "--timeout-seconds",
        format_number(
            pipeline["timeout_seconds"]
        ),
        "--overwrite",
    ]

    if verbose:
        command.append("--verbose")

    return command


def run_replicate(
    protocol_path: Path,
    generator_script: Path,
    validation_script: Path,
    evaluator_script: Path,
    selection_analyzer_script: Path,
    solver: Path,
    output_dir: Path,
    scenario: str,
    sample_size: int,
    censoring_target: float,
    signal_level: str,
    stage: str,
    replicate_index: int,
    overwrite: bool,
    verbose: bool,
) -> pd.DataFrame:
    protocol_path = protocol_path.resolve()
    generator_script = generator_script.resolve()
    validation_script = validation_script.resolve()
    evaluator_script = evaluator_script.resolve()
    selection_analyzer_script = (
        selection_analyzer_script.resolve()
    )
    solver = solver.resolve()
    output_dir = output_dir.resolve()

    for path in (
        protocol_path,
        generator_script,
        validation_script,
        evaluator_script,
        selection_analyzer_script,
        solver,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    if not solver.stat().st_mode & 0o111:
        raise PermissionError(
            f"Solver is not executable: {solver}"
        )

    protocol = read_json(protocol_path)

    validate_stage(
        protocol,
        protocol_path,
        stage,
        replicate_index,
    )

    prepare_output_directory(
        output_dir,
        overwrite,
    )

    dataset_dir = output_dir / "dataset"
    validation_dir = output_dir / "validation"
    oracle_dir = output_dir / "oracle"
    logs_dir = output_dir / "logs"

    replacements = [
        (str(output_dir), "$REPLICATE"),
        (str(protocol_path), "$PROTOCOL"),
        (str(generator_script), "$GENERATOR"),
        (str(validation_script), "$VALIDATION"),
        (str(evaluator_script), "$EVALUATOR"),
        (
            str(selection_analyzer_script),
            "$SELECTION_ANALYZER",
        ),
        (str(solver), "$SOLVER"),
        (str(Path(sys.executable).resolve()), "$PYTHON"),
        (str(sys.executable), "$PYTHON"),
        (str(ROOT), "$REPO"),
    ]

    generator_command = [
        sys.executable,
        str(generator_script),
        "--protocol",
        str(protocol_path),
        "--output-dir",
        str(dataset_dir),
        "--scenario",
        scenario,
        "--sample-size",
        str(sample_size),
        "--censoring-target",
        format_number(censoring_target),
        "--signal-level",
        signal_level,
        "--stage",
        stage,
        "--replicate-index",
        str(replicate_index),
        "--overwrite",
    ]

    run_logged(
        generator_command,
        logs_dir / "generate.log",
        replacements,
        verbose,
    )

    dataset_metadata_path = (
        dataset_dir / "metadata.json"
    )

    if not dataset_metadata_path.is_file():
        raise RuntimeError(
            "Generator did not produce metadata.json"
        )

    dataset_metadata = read_json(
        dataset_metadata_path
    )

    recorded = dataset_metadata["cell"]

    expected = {
        "scenario": scenario,
        "sample_size": sample_size,
        "censoring_target": censoring_target,
        "signal_level": signal_level,
    }

    for key, value in expected.items():
        observed = recorded[key]

        if isinstance(value, float):
            equal = abs(
                float(observed) - value
            ) <= 1e-12
        else:
            equal = observed == value

        if not equal:
            raise RuntimeError(
                f"Generated cell mismatch for {key}: "
                f"{observed!r} != {value!r}"
            )

    seed = int(dataset_metadata["seed"])

    validation_command = build_validation_command(
        protocol=protocol,
        validation_script=validation_script,
        solver=solver,
        dataset_dir=dataset_dir,
        validation_dir=validation_dir,
        seed=seed,
        sample_size=sample_size,
        verbose=verbose,
    )

    run_logged(
        validation_command,
        logs_dir / "validation.log",
        replacements,
        verbose,
    )

    evaluator_command = [
        sys.executable,
        str(evaluator_script),
        "--protocol",
        str(protocol_path),
        "--dataset-dir",
        str(dataset_dir),
        "--validation-dir",
        str(validation_dir),
        "--output-dir",
        str(oracle_dir),
        "--overwrite",
    ]

    run_logged(
        evaluator_command,
        logs_dir / "oracle.log",
        replacements,
        verbose,
    )

    selection_oracle_path = (
        output_dir
        / "selection_oracle_trajectory.csv"
    )
    selection_analyzer_command = [
        sys.executable,
        str(selection_analyzer_script),
        "--replicate-dir",
        str(output_dir),
        "--protocol",
        str(protocol_path),
        "--evaluator",
        str(evaluator_script),
        "--output",
        str(selection_oracle_path),
    ]

    run_logged(
        selection_analyzer_command,
        logs_dir / "selection_oracle.log",
        replacements,
        verbose,
    )

    if not selection_oracle_path.is_file():
        raise RuntimeError(
            "Selection analyzer did not produce "
            "selection_oracle_trajectory.csv"
        )

    oracle_summary_path = (
        oracle_dir / "oracle_summary.csv"
    )

    if not oracle_summary_path.is_file():
        raise RuntimeError(
            "Evaluator did not produce oracle_summary.csv"
        )

    summary = pd.read_csv(
        oracle_summary_path
    )

    expected_methods = {
        str(value)
        for value in protocol[
            "pipeline"
        ]["methods"]
    }

    if set(summary["method"]) != expected_methods:
        raise RuntimeError(
            "Oracle summary methods differ from "
            "the protocol."
        )

    selection_trajectory = pd.read_csv(
        selection_oracle_path
    )

    required_trajectory_columns = {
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
    }

    missing_trajectory_columns = (
        required_trajectory_columns
        - set(selection_trajectory.columns)
    )

    if missing_trajectory_columns:
        raise RuntimeError(
            "Selection oracle trajectory lacks "
            f"columns: "
            f"{sorted(missing_trajectory_columns)}"
        )

    selection_trajectory[
        "_selected_flag"
    ] = selection_trajectory[
        "selected"
    ].map(parse_bool)

    selected_candidates = (
        selection_trajectory.loc[
            selection_trajectory[
                "_selected_flag"
            ]
        ]
        .copy()
    )

    selected_counts = (
        selected_candidates.groupby(
            "method"
        ).size()
    )

    if (
        set(selected_counts.index)
        != expected_methods
        or not selected_counts.eq(1).all()
    ):
        raise RuntimeError(
            "Each method must have exactly one "
            "selected trajectory candidate."
        )

    oracle_best_rows: list[
        dict[str, Any]
    ] = []

    for method, group in (
        selection_trajectory.groupby(
            "method",
            sort=False,
        )
    ):
        oracle_best_ise = float(
            group[
                "validation_oracle_ise"
            ].min()
        )
        tied = group.loc[
            (
                group[
                    "validation_oracle_ise"
                ]
                - oracle_best_ise
            ).abs()
            <= 1e-12
        ]

        oracle_best_rows.append(
            {
                "method": method,
                (
                    "selection_oracle_best_ise"
                ): oracle_best_ise,
                (
                    "selection_oracle_best_lambda_min"
                ): float(
                    tied["lambda"].min()
                ),
            }
        )

    selection_selected_summary = (
        selected_candidates[
            [
                "method",
                "lambda",
                "num_splits",
                "validation_ibs",
                "validation_oracle_ise",
                "validation_oracle_iae",
                "partition_agreement",
                "root_feature_recovery",
                "oracle_ise_regret",
            ]
        ]
        .rename(
            columns={
                "lambda": (
                    "selection_candidate_lambda"
                ),
                "num_splits": (
                    "selection_candidate_num_splits"
                ),
                "validation_ibs": (
                    "selection_candidate_validation_ibs"
                ),
                "validation_oracle_ise": (
                    "selection_candidate_oracle_ise"
                ),
                "validation_oracle_iae": (
                    "selection_candidate_oracle_iae"
                ),
                "partition_agreement": (
                    "selection_candidate_"
                    "partition_agreement"
                ),
                "root_feature_recovery": (
                    "selection_candidate_"
                    "root_feature_recovery"
                ),
                "oracle_ise_regret": (
                    "selection_oracle_ise_regret"
                ),
            }
        )
        .merge(
            pd.DataFrame(
                oracle_best_rows
            ),
            on="method",
            how="left",
            validate="one_to_one",
        )
    )

    summary = summary.merge(
        selection_selected_summary,
        on="method",
        how="left",
        validate="one_to_one",
    )

    if (
        "selected_lambda"
        not in summary.columns
    ):
        raise RuntimeError(
            "Oracle summary lacks selected_lambda."
        )

    for row in summary.itertuples(
        index=False
    ):
        if not abs(
            float(row.selected_lambda)
            - float(
                row.selection_candidate_lambda
            )
        ) <= 1e-12:
            raise RuntimeError(
                "Selected lambda differs between "
                "final and trajectory summaries for "
                f"method={row.method!r}"
            )

    if "run_dir" in summary.columns:
        raise RuntimeError(
            "Oracle summary retained an absolute run_dir."
        )

    if "run_dir_relative" in summary.columns:
        summary.rename(
            columns={
                "run_dir_relative": (
                    "validation_run_dir_relative"
                )
            },
            inplace=True,
        )
        summary[
            "validation_run_dir_relative"
        ] = summary[
            "validation_run_dir_relative"
        ].map(
            lambda value: str(
                Path("validation")
                / Path(str(value))
            )
        )

    prefix = {
        "dataset_id": dataset_metadata[
            "dataset_id"
        ],
        "stage": stage,
        "cell_index": int(
            dataset_metadata["cell_index"]
        ),
        "replicate_index": replicate_index,
        "seed": seed,
        "scenario": scenario,
        "sample_size": sample_size,
        "censoring_target": censoring_target,
        "signal_level": signal_level,
        "realized_censoring_rate": float(
            dataset_metadata[
                "censoring"
            ]["realized_rate"]
        ),
    }

    for column, value in reversed(
        list(prefix.items())
    ):
        if column in summary.columns:
            inherited = summary[column]

            def matches_prefix(observed: Any) -> bool:
                if pd.isna(observed):
                    return False

                if isinstance(value, float):
                    return (
                        abs(
                            float(observed)
                            - float(value)
                        )
                        <= 1e-12
                    )

                if (
                    isinstance(value, int)
                    and not isinstance(value, bool)
                ):
                    return int(observed) == value

                return str(observed) == str(value)

            mismatched = [
                observed
                for observed in inherited
                if not matches_prefix(observed)
            ]

            if mismatched:
                raise RuntimeError(
                    f"Inherited {column!r} values "
                    f"differ from replicate metadata: "
                    f"{mismatched[:5]}"
                )

            summary.drop(
                columns=[column],
                inplace=True,
            )

        summary.insert(
            0,
            column,
            value,
        )

    for column in summary.columns:
        if summary[column].dtype == object:
            for value in summary[
                column
            ].dropna():
                if Path(str(value)).is_absolute():
                    raise RuntimeError(
                        "Replicate summary contains an "
                        f"absolute path in {column}: {value}"
                    )

    replicate_summary_path = (
        output_dir / "replicate_summary.csv"
    )
    summary.to_csv(
        replicate_summary_path,
        index=False,
    )

    record: dict[str, Any] = {
        "format_version": 1,
        "benchmark_name": protocol[
            "benchmark_name"
        ],
        "dataset_id": dataset_metadata[
            "dataset_id"
        ],
        "stage": stage,
        "cell_index": int(
            dataset_metadata["cell_index"]
        ),
        "replicate_index": replicate_index,
        "seed": seed,
        "cell": recorded,
        "realized_censoring_rate": float(
            dataset_metadata[
                "censoring"
            ]["realized_rate"]
        ),
        "protocol": {
            "path": portable_path(protocol_path),
            "sha256": sha256_file(protocol_path),
            "status": protocol["status"],
        },
        "executables": {
            "solver": {
                "path": portable_path(solver),
                "sha256": sha256_file(solver),
            },
            "generator": {
                "path": portable_path(
                    generator_script
                ),
                "sha256": sha256_file(
                    generator_script
                ),
            },
            "validation": {
                "path": portable_path(
                    validation_script
                ),
                "sha256": sha256_file(
                    validation_script
                ),
            },
            "evaluator": {
                "path": portable_path(
                    evaluator_script
                ),
                "sha256": sha256_file(
                    evaluator_script
                ),
            },
            "selection_analyzer": {
                "path": portable_path(
                    selection_analyzer_script
                ),
                "sha256": sha256_file(
                    selection_analyzer_script
                ),
            },
        },
        "files": {
            "dataset_metadata": (
                "dataset/metadata.json"
            ),
            "validation_experiment": (
                "validation/experiment.json"
            ),
            "validation_final_summary": (
                "validation/final_summary.csv"
            ),
            "oracle_summary": (
                "oracle/oracle_summary.csv"
            ),
            "oracle_metrics": (
                "oracle/oracle_metrics.json"
            ),
            "selection_oracle_trajectory": (
                "selection_oracle_trajectory.csv"
            ),
            "replicate_summary": (
                "replicate_summary.csv"
            ),
        },
        "logs": {
            "generation": "logs/generate.log",
            "validation": "logs/validation.log",
            "oracle": "logs/oracle.log",
            "selection_oracle": (
                "logs/selection_oracle.log"
            ),
        },
    }

    assert_relative_strings(record)

    write_json(
        output_dir / "replicate.json",
        record,
    )

    print(
        f"dataset_id={record['dataset_id']}"
    )
    print(f"seed={seed}")
    print(
        f"replicate_summary={replicate_summary_path}"
    )
    print(
        f"replicate_metadata="
        f"{output_dir / 'replicate.json'}"
    )

    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run one complete "
            "known-truth replicate."
        )
    )

    parser.add_argument(
        "--protocol",
        type=Path,
        default=DEFAULT_PROTOCOL,
    )
    parser.add_argument(
        "--generator-script",
        type=Path,
        default=DEFAULT_GENERATOR,
    )
    parser.add_argument(
        "--validation-script",
        type=Path,
        default=DEFAULT_VALIDATION,
    )
    parser.add_argument(
        "--evaluator-script",
        type=Path,
        default=DEFAULT_EVALUATOR,
    )
    parser.add_argument(
        "--selection-analyzer",
        type=Path,
        default=DEFAULT_SELECTION_ANALYZER,
    )
    parser.add_argument(
        "--solver",
        required=True,
        type=Path,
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
        choices=[
            "confirmatory",
        ],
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
    parser.add_argument(
        "--verbose",
        action="store_true",
    )

    return parser


def main() -> int:
    args = build_parser().parse_args()

    run_replicate(
        protocol_path=args.protocol,
        generator_script=args.generator_script,
        validation_script=args.validation_script,
        evaluator_script=args.evaluator_script,
        selection_analyzer_script=(
            args.selection_analyzer
        ),
        solver=args.solver,
        output_dir=args.output_dir,
        scenario=args.scenario,
        sample_size=args.sample_size,
        censoring_target=args.censoring_target,
        signal_level=args.signal_level,
        stage=args.stage,
        replicate_index=args.replicate_index,
        overwrite=args.overwrite,
        verbose=args.verbose,
    )

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)

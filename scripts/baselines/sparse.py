#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time

from concurrent.futures import (
    ThreadPoolExecutor,
    as_completed,
)

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

FIT_WORKER = (
    ROOT
    / "scripts"
    / "baselines/worker.py"
)

DATASETS = [
    "Pbc3",
    "GBSG2",
    "colon",
    "TRACE",
    "veteran",
    "Aids2",
    "whas500",
    "flchain",
    "Framingham",
    "Rossi",
]

SEEDS = [1, 2, 3, 4, 5]

REGULARIZATION_GRID = [
    0.001,
    0.0025,
    0.005,
    0.01,
    0.02,
]

MIN_LEAF = {
    "Pbc3": 10,
    "GBSG2": 15,
    "colon": 20,
    "TRACE": 40,
    "veteran": 10,
    "Aids2": 57,
    "whas500": 10,
    "flchain": 158,
    "Framingham": 94,
    "Rossi": 10,
}

CANONICAL_ROOTS = {
    "Pbc3": [
        "results/multihorizon_validation/Pbc3/shared_seeds_1_5",
        "results/multihorizon_validation/Pbc3/independent_seeds_1_5",
    ],

    "GBSG2": [
        "results/multihorizon_validation/GBSG2/shared_seeds_1_5",
        "results/multihorizon_validation/GBSG2/independent_seeds_1_5",
    ],

    "colon": [
        "results/multihorizon_validation/colon/all_methods_seeds_1_5",
    ],

    "TRACE": [
        "results/multihorizon_validation/benchmark/TRACE",
    ],

    "veteran": [
        "results/multihorizon_validation/benchmark/veteran",
    ],

    "Aids2": [
        "results/multihorizon_validation/benchmark/Aids2",
    ],

    "whas500": [
        "results/multihorizon_validation/benchmark/whas500",
    ],

    "flchain": [
        "results/multihorizon_validation/benchmark/flchain",
    ],

    "Framingham": [
        "results/multihorizon_validation/benchmark/Framingham",
    ],

    "Rossi": [
        "results/multihorizon_validation/benchmark/Rossi",
    ],
}


def prepared_complete(path):
    required = [
        "metadata.json",
        "train_multihorizon.csv",
        "test_multihorizon.csv",
        "train_reference.csv",
        "test_reference.csv",
    ]

    return (
        path.is_dir()
        and all(
            (path / name).is_file()
            for name in required
        )
    )


def experiment_complete(path):
    return (
        prepared_complete(
            path / "selection_prepared"
        )
        and
        prepared_complete(
            path / "final_prepared"
        )
    )


def resolve_run(dataset, seed):

    for relative in CANONICAL_ROOTS[dataset]:

        candidate = (
            ROOT
            / relative
            / f"seed{seed}"
        )

        if experiment_complete(candidate):
            return candidate

    if dataset == "flchain":

        isolated = (
            ROOT
            / "results"
            / "multihorizon_validation"
            / "benchmark"
            / "flchain"
            / "_isolated_jobs"
        )

        candidates = list(
            isolated.glob(
                f"seed{seed}.*/seed{seed}"
            )
        )

        candidates.sort(
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

        for candidate in candidates:

            if experiment_complete(candidate):
                return candidate

    return None


def read_json(path):
    with open(path) as handle:
        return json.load(handle)


def run_fresh_fit(
    prepared_dir,
    regularization,
    min_leaf,
    osst_workers,
    time_limit,
    json_path,
    log_path,
):
    json_path = Path(json_path)
    log_path = Path(log_path)

    json_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if json_path.exists():
        json_path.unlink()

    command = [
        sys.executable,
        "-u",
        str(FIT_WORKER),

        "--prepared-dir",
        str(prepared_dir),

        "--regularization",
        f"{regularization:.17g}",

        "--min-leaf",
        str(min_leaf),

        "--osst-workers",
        str(osst_workers),

        "--time-limit",
        f"{time_limit:.17g}",

        "--result-json",
        str(json_path),
    ]

    env = os.environ.copy()

    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    started = time.perf_counter()

    try:

        with open(
            log_path,
            "w",
        ) as log:

            completed = subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                timeout=time_limit + 180,
                check=False,
            )

        wall_seconds = (
            time.perf_counter()
            - started
        )

        if (
            completed.returncode == 0
            and json_path.is_file()
        ):

            payload = read_json(
                json_path
            )

            payload["wall_seconds"] = (
                wall_seconds
            )

            payload["return_code"] = (
                completed.returncode
            )

            return payload


        return {
            "status":
                "FAIL",

            "regularization":
                regularization,

            "ibs":
                np.nan,

            "leaves":
                np.nan,

            "nodes":
                np.nan,

            "fit_seconds":
                np.nan,

            "wall_seconds":
                wall_seconds,

            "return_code":
                completed.returncode,

            "message":
                (
                    f"OSST child process returned "
                    f"{completed.returncode}"
                ),

            "log":
                str(log_path),
        }


    except subprocess.TimeoutExpired:

        return {
            "status":
                "TIMEOUT",

            "regularization":
                regularization,

            "ibs":
                np.nan,

            "leaves":
                np.nan,

            "nodes":
                np.nan,

            "fit_seconds":
                np.nan,

            "wall_seconds":
                time.perf_counter()
                - started,

            "return_code":
                np.nan,

            "message":
                "external subprocess timeout",

            "log":
                str(log_path),
        }


    except Exception as exc:

        return {
            "status":
                "FAIL",

            "regularization":
                regularization,

            "ibs":
                np.nan,

            "leaves":
                np.nan,

            "nodes":
                np.nan,

            "fit_seconds":
                np.nan,

            "wall_seconds":
                time.perf_counter()
                - started,

            "return_code":
                np.nan,

            "message":
                f"{type(exc).__name__}: {exc}",

            "log":
                str(log_path),
        }


def one_seed(
    dataset,
    seed,
    output_root,
    osst_workers,
    time_limit,
):
    output_root = Path(
        output_root
    )

    dataset_dir = (
        output_root
        / dataset
    )

    dataset_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    result_file = (
        dataset_dir
        / f"seed{seed}.csv"
    )

    validation_file = (
        dataset_dir
        / f"seed{seed}_validation.csv"
    )

    fit_dir = (
        dataset_dir
        / f"seed{seed}_fits"
    )

    fit_dir.mkdir(
        parents=True,
        exist_ok=True,
    )


    if result_file.is_file():

        try:

            old = pd.read_csv(
                result_file
            )

            if (
                len(old) == 1
                and str(
                    old.iloc[0]["status"]
                ) == "PASS"
            ):

                print(
                    f"{dataset} seed={seed}: "
                    "already complete",
                    flush=True,
                )

                return

        except Exception:
            pass


    source_run = resolve_run(
        dataset,
        seed,
    )

    if source_run is None:

        print(
            f"{dataset} seed={seed}: "
            "prepared data unavailable",
            flush=True,
        )

        return


    selection_dir = (
        source_run
        / "selection_prepared"
    )

    final_dir = (
        source_run
        / "final_prepared"
    )

    min_leaf = (
        MIN_LEAF[dataset]
    )

    started = time.perf_counter()

    validation_rows = []



    for regularization in REGULARIZATION_GRID:

        token = (
            f"{regularization:.8g}"
            .replace(".", "p")
        )

        payload = run_fresh_fit(
            prepared_dir=
                selection_dir,

            regularization=
                regularization,

            min_leaf=
                min_leaf,

            osst_workers=
                osst_workers,

            time_limit=
                time_limit,

            json_path=
                fit_dir
                / f"selection_lambda_{token}.json",

            log_path=
                fit_dir
                / f"selection_lambda_{token}.log",
        )

        validation_rows.append({
            "regularization":
                regularization,

            "status":
                payload.get(
                    "status",
                    "FAIL",
                ),

            "validation_ibs":
                payload.get(
                    "ibs",
                    np.nan,
                ),

            "leaves":
                payload.get(
                    "leaves",
                    np.nan,
                ),

            "nodes":
                payload.get(
                    "nodes",
                    np.nan,
                ),

            "fit_seconds":
                payload.get(
                    "fit_seconds",
                    np.nan,
                ),

            "wall_seconds":
                payload.get(
                    "wall_seconds",
                    np.nan,
                ),

            "return_code":
                payload.get(
                    "return_code",
                    np.nan,
                ),

            "message":
                payload.get(
                    "message",
                    "",
                ),
        })


    validation = pd.DataFrame(
        validation_rows
    )

    validation.to_csv(
        validation_file,
        index=False,
    )


    passed = validation[
        (validation["status"] == "PASS")
        &
        np.isfinite(
            pd.to_numeric(
                validation["validation_ibs"],
                errors="coerce",
            )
        )
    ].copy()


    if passed.empty:

        row = {
            "dataset":
                dataset,

            "seed":
                seed,

            "method":
                "OSST",

            "status":
                "FAIL",

            "selected_regularization":
                np.nan,

            "min_leaf":
                min_leaf,

            "validation_ibs":
                np.nan,

            "test_ibs":
                np.nan,

            "leaves":
                np.nan,

            "nodes":
                np.nan,

            "wall_seconds":
                time.perf_counter()
                - started,

            "source_run":
                str(source_run),

            "message":
                "No validation candidate completed successfully.",
        }

        pd.DataFrame(
            [row]
        ).to_csv(
            result_file,
            index=False,
        )

        print(
            f"{dataset} seed={seed}: "
            "FAIL — no valid lambda",
            flush=True,
        )

        return


    best_ibs = float(
        passed["validation_ibs"].min()
    )

    tolerance = (
        1e-12
        * (1.0 + abs(best_ibs))
    )

    eligible = passed[
        passed["validation_ibs"]
        <= best_ibs + tolerance
    ].copy()

    eligible.sort_values(
        [
            "leaves",
            "nodes",
            "regularization",
        ],
        inplace=True,
    )

    best = eligible.iloc[0]

    selected_regularization = float(
        best["regularization"]
    )

    validation_ibs = float(
        best["validation_ibs"]
    )



    final_payload = run_fresh_fit(
        prepared_dir=
            final_dir,

        regularization=
            selected_regularization,

        min_leaf=
            min_leaf,

        osst_workers=
            osst_workers,

        time_limit=
            time_limit,

        json_path=
            fit_dir
            / "final.json",

        log_path=
            fit_dir
            / "final.log",
    )


    if (
        final_payload.get("status")
        == "PASS"
    ):

        row = {
            "dataset":
                dataset,

            "seed":
                seed,

            "method":
                "OSST",

            "status":
                "PASS",

            "selected_regularization":
                selected_regularization,

            "min_leaf":
                min_leaf,

            "validation_ibs":
                validation_ibs,

            "test_ibs":
                final_payload["ibs"],

            "leaves":
                final_payload["leaves"],

            "nodes":
                final_payload["nodes"],

            "final_fit_seconds":
                final_payload.get(
                    "fit_seconds",
                    np.nan,
                ),

            "wall_seconds":
                time.perf_counter()
                - started,

            "source_run":
                str(source_run),

            "message":
                "",
        }

        pd.DataFrame(
            [row]
        ).to_csv(
            result_file,
            index=False,
        )

        print(
            f"{dataset} seed={seed}: "
            f"PASS "
            f"test_IBS={float(final_payload['ibs']):.10f} "
            f"lambda={selected_regularization:.6g} "
            f"leaves={int(final_payload['leaves'])}",
            flush=True,
        )


    else:

        row = {
            "dataset":
                dataset,

            "seed":
                seed,

            "method":
                "OSST",

            "status":
                "FAIL",

            "selected_regularization":
                selected_regularization,

            "min_leaf":
                min_leaf,

            "validation_ibs":
                validation_ibs,

            "test_ibs":
                np.nan,

            "leaves":
                np.nan,

            "nodes":
                np.nan,

            "final_fit_seconds":
                np.nan,

            "wall_seconds":
                time.perf_counter()
                - started,

            "source_run":
                str(source_run),

            "message":
                (
                    "Fresh-process final fit failed: "
                    + str(
                        final_payload.get(
                            "message",
                            "",
                        )
                    )
                ),
        }

        pd.DataFrame(
            [row]
        ).to_csv(
            result_file,
            index=False,
        )

        print(
            f"{dataset} seed={seed}: "
            "FAIL final fresh-process fit",
            flush=True,
        )


def build_summary(output_root):

    files = sorted(
        path
        for path in output_root.glob(
            "*/seed*.csv"
        )
        if not path.name.endswith(
            "_validation.csv"
        )
    )

    frames = []

    for path in files:
        try:
            frames.append(
                pd.read_csv(path)
            )
        except Exception:
            pass


    if not frames:
        print(
            "No OSST result files.",
            flush=True,
        )
        return


    all_results = pd.concat(
        frames,
        ignore_index=True,
    )

    all_results.to_csv(
        output_root
        / "all_seed_results.csv",
        index=False,
    )


    passed = all_results[
        all_results["status"]
        == "PASS"
    ].copy()


    rows = []

    for dataset in DATASETS:

        group = passed[
            passed["dataset"]
            == dataset
        ]

        ibs = pd.to_numeric(
            group["test_ibs"],
            errors="coerce",
        ).dropna()

        leaves = pd.to_numeric(
            group["leaves"],
            errors="coerce",
        ).dropna()

        n = len(ibs)

        rows.append({
            "dataset":
                dataset,

            "method":
                "OSST",

            "num_seeds":
                n,

            "test_ibs_mean":
                ibs.mean()
                if n else np.nan,

            "test_ibs_sd":
                ibs.std(ddof=1)
                if n > 1 else np.nan,

            "test_ibs_se":
                (
                    ibs.std(ddof=1)
                    / math.sqrt(n)
                )
                if n > 1
                else np.nan,

            "leaves_mean":
                leaves.mean()
                if len(leaves)
                else np.nan,
        })


    summary = pd.DataFrame(
        rows
    )

    summary.to_csv(
        output_root
        / "aggregate_summary.csv",
        index=False,
    )

    print()
    print("=" * 115)
    print("OSST V2 AGGREGATE")
    print("=" * 115)

    print(
        summary.to_string(
            index=False
        )
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--workers",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--osst-workers",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--time-limit",
        type=float,
        default=3600,
    )

    parser.add_argument(
        "--output-root",
        default=str(
            ROOT
            / "results"
            / "tmlr_baselines"
            / "osst_aligned"
        ),
    )

    args = parser.parse_args()

    output_root = Path(
        args.output_root
    )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    tasks = []

    for dataset in DATASETS:
        for seed in SEEDS:

            if resolve_run(
                dataset,
                seed,
            ) is not None:

                tasks.append(
                    (dataset, seed)
                )


    print(
        f"Available tasks: {len(tasks)}/50",
        flush=True,
    )

    print(
        "Regularization grid:",
        REGULARIZATION_GRID,
        flush=True,
    )

    print(
        f"Concurrent dataset-seeds: {args.workers}",
        flush=True,
    )

    print(
        f"OSST native workers per fit: {args.osst_workers}",
        flush=True,
    )

    print(
        "Isolation: ONE FRESH PYTHON PROCESS PER OSST FIT",
        flush=True,
    )

    print()


    with ThreadPoolExecutor(
        max_workers=args.workers
    ) as pool:

        futures = [
            pool.submit(
                one_seed,
                dataset,
                seed,
                str(output_root),
                args.osst_workers,
                args.time_limit,
            )
            for dataset, seed in tasks
        ]

        for future in as_completed(
            futures
        ):

            try:
                future.result()

            except Exception as exc:

                print(
                    "ORCHESTRATOR ERROR:",
                    type(exc).__name__,
                    str(exc),
                    flush=True,
                )


    build_summary(
        output_root
    )


if __name__ == "__main__":
    main()

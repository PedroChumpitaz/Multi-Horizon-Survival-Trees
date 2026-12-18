#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from pystreed import STreeDSurvivalAnalysis


ROOT = Path(__file__).resolve().parents[2]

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



def fixed_baseline_cumulative_hazard(self, events, times):

    ts = {}
    n = len(events)

    for event, t in zip(events, times):

        if t not in ts:
            ts[t] = [0, 0]

        ts[t][int(event)] += 1

    hazard = {
        0: 1 / (n + 1)
    }

    at_risk = n
    cumulative = 0.0

    for t in sorted(ts.keys()):

        censored, died = ts[t]

        cumulative += died / at_risk
        at_risk -= died + censored

        if died > 0:
            hazard[t] = cumulative

    keys = list(hazard.keys())

    def f(x):

        if x in hazard:
            return hazard[x]

        a = 0
        b = len(keys) - 1

        while a != b:

            mid = (a + b + 1) // 2

            if keys[mid] > x:
                b = mid - 1
            else:
                a = mid

        return hazard[keys[a]]

    return f


STreeDSurvivalAnalysis._compute_baseline_cumulative_hazard_function = (
    fixed_baseline_cumulative_hazard
)


def numbered(columns, prefix):

    return sorted(
        [c for c in columns if c.startswith(prefix)],
        key=lambda c: int(c[len(prefix):]),
    )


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
            (path / filename).is_file()
            for filename in required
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

    for relative_root in CANONICAL_ROOTS[dataset]:

        candidate = (
            ROOT
            / relative_root
            / f"seed{seed}"
        )

        if experiment_complete(candidate):
            return candidate

    if dataset == "flchain":

        isolated_root = (
            ROOT
            / "results"
            / "multihorizon_validation"
            / "benchmark"
            / "flchain"
            / "_isolated_jobs"
        )

        candidates = list(
            isolated_root.glob(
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


def load_prepared(path):

    with open(path / "metadata.json") as handle:
        metadata = json.load(handle)

    train = pd.read_csv(
        path / "train_multihorizon.csv"
    )

    test = pd.read_csv(
        path / "test_multihorizon.csv"
    )

    train_reference = pd.read_csv(
        path / "train_reference.csv"
    )

    xcols = numbered(
        train.columns,
        "x",
    )

    zcols = numbered(
        test.columns,
        "z",
    )

    wcols = numbered(
        test.columns,
        "w",
    )

    event = (
        pd.to_numeric(
            train_reference["event"],
            errors="raise",
        )
        .astype(bool)
        .to_numpy()
    )

    observed_time = (
        pd.to_numeric(
            train_reference["observed_time"],
            errors="raise",
        )
        .astype(float)
        .to_numpy()
    )

    target = pd.DataFrame({
        1: event,
        0: observed_time,
    })

    y = target[[1, 0]].to_records(
        index=False,
        column_dtypes={
            1: bool,
            0: np.double,
        },
    )

    grid = np.asarray(
        metadata["time_grid"],
        dtype=float,
    )

    alpha = np.asarray(
        metadata["time_weights"],
        dtype=float,
    )

    return {
        "X_train":
            train[xcols].to_numpy(dtype=float),

        "X_test":
            test[xcols].to_numpy(dtype=float),

        "y":
            y,

        "z":
            test[zcols].to_numpy(dtype=float),

        "w":
            test[wcols].to_numpy(dtype=float),

        "grid":
            grid,

        "alpha":
            alpha,
    }


def common_ibs(pred, z, w, alpha):

    pred = np.asarray(
        pred,
        dtype=float,
    )

    if pred.shape != z.shape:

        raise RuntimeError(
            f"prediction shape {pred.shape} "
            f"does not match target shape {z.shape}"
        )

    mass = w.sum(axis=0)

    if np.any(mass <= 0):

        raise RuntimeError(
            "zero IPCW mass at one or more horizons"
        )

    brier = (
        w * np.square(z - pred)
    ).sum(axis=0) / mass

    return float(
        np.dot(alpha, brier)
        / alpha.sum()
    )


def survival_predictions(model, X, grid):

    functions = (
        model.predict_survival_function(X)
    )

    predictions = np.empty(
        (len(X), len(grid)),
        dtype=float,
    )

    for i, function in enumerate(functions):

        values = np.asarray(
            function(grid),
            dtype=float,
        )

        if values.shape != (len(grid),):

            raise RuntimeError(
                f"unexpected prediction shape {values.shape}"
            )

        predictions[i, :] = values

    return predictions


def fit_and_evaluate(
    data,
    max_nodes,
    min_leaf,
    seed,
    time_limit,
):

    model = STreeDSurvivalAnalysis(
        max_depth=2,
        max_num_nodes=max_nodes,
        min_leaf_node_size=min_leaf,
        time_limit=time_limit,
        random_seed=seed,
        verbose=False,
    )

    model.fit(
        data["X_train"],
        data["y"],
    )

    predictions = survival_predictions(
        model,
        data["X_test"],
        data["grid"],
    )

    score = common_ibs(
        predictions,
        data["z"],
        data["w"],
        data["alpha"],
    )

    return score


def one_task(
    dataset,
    seed,
    output_root,
    time_limit,
):

    output_root = Path(output_root)

    dataset_dir = (
        output_root / dataset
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


    if result_file.is_file():

        try:

            old = pd.read_csv(result_file)

            if (
                len(old) == 1
                and old.iloc[0]["status"] == "PASS"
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


    selection = load_prepared(
        source_run
        / "selection_prepared"
    )

    final = load_prepared(
        source_run
        / "final_prepared"
    )


    if not np.allclose(
        selection["grid"],
        final["grid"],
        rtol=0,
        atol=1e-12,
    ):

        raise RuntimeError(
            f"{dataset} seed={seed}: "
            "selection/final grids differ"
        )


    if not np.allclose(
        selection["alpha"],
        final["alpha"],
        rtol=0,
        atol=1e-12,
    ):

        raise RuntimeError(
            f"{dataset} seed={seed}: "
            "selection/final time weights differ"
        )


    min_leaf = MIN_LEAF[dataset]

    started = time.perf_counter()

    candidate_rows = []


    for max_nodes in [0, 1, 2, 3]:

        candidate_start = (
            time.perf_counter()
        )

        try:

            validation_ibs = fit_and_evaluate(
                selection,
                max_nodes=max_nodes,
                min_leaf=min_leaf,
                seed=seed,
                time_limit=time_limit,
            )

            candidate_rows.append({
                "max_num_nodes":
                    max_nodes,

                "status":
                    "PASS",

                "validation_ibs":
                    validation_ibs,

                "seconds":
                    time.perf_counter()
                    - candidate_start,

                "message":
                    "",
            })

        except Exception as exc:

            candidate_rows.append({
                "max_num_nodes":
                    max_nodes,

                "status":
                    "FAIL",

                "validation_ibs":
                    np.nan,

                "seconds":
                    time.perf_counter()
                    - candidate_start,

                "message":
                    f"{type(exc).__name__}: {exc}",
            })


    candidates = pd.DataFrame(
        candidate_rows
    )

    candidates.to_csv(
        validation_file,
        index=False,
    )


    passed = candidates[
        (candidates["status"] == "PASS")
        &
        np.isfinite(
            candidates["validation_ibs"]
        )
    ].copy()


    if passed.empty:

        row = {
            "dataset":
                dataset,

            "seed":
                seed,

            "method":
                "SurTree",

            "status":
                "FAIL",

            "selected_max_num_nodes":
                np.nan,

            "min_leaf_node_size":
                min_leaf,

            "validation_ibs":
                np.nan,

            "test_ibs":
                np.nan,

            "wall_seconds":
                time.perf_counter()
                - started,

            "source_run":
                str(source_run),

            "message":
                "No SurTree validation candidate completed.",
        }

        pd.DataFrame(
            [row]
        ).to_csv(
            result_file,
            index=False,
        )

        print(
            f"{dataset} seed={seed}: FAIL "
            "no valid candidate",
            flush=True,
        )

        return


    passed.sort_values(
        [
            "validation_ibs",
            "max_num_nodes",
        ],
        inplace=True,
    )


    best = passed.iloc[0]

    selected_nodes = int(
        best["max_num_nodes"]
    )

    validation_ibs = float(
        best["validation_ibs"]
    )


    try:

        test_ibs = fit_and_evaluate(
            final,
            max_nodes=selected_nodes,
            min_leaf=min_leaf,
            seed=seed,
            time_limit=time_limit,
        )

        row = {
            "dataset":
                dataset,

            "seed":
                seed,

            "method":
                "SurTree",

            "status":
                "PASS",

            "selected_max_num_nodes":
                selected_nodes,

            "min_leaf_node_size":
                min_leaf,

            "validation_ibs":
                validation_ibs,

            "test_ibs":
                test_ibs,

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
            f"PASS test_IBS={test_ibs:.10f} "
            f"nodes={selected_nodes}",
            flush=True,
        )

    except Exception as exc:

        row = {
            "dataset":
                dataset,

            "seed":
                seed,

            "method":
                "SurTree",

            "status":
                "FAIL",

            "selected_max_num_nodes":
                selected_nodes,

            "min_leaf_node_size":
                min_leaf,

            "validation_ibs":
                validation_ibs,

            "test_ibs":
                np.nan,

            "wall_seconds":
                time.perf_counter()
                - started,

            "source_run":
                str(source_run),

            "message":
                f"{type(exc).__name__}: {exc}",
        }

        pd.DataFrame(
            [row]
        ).to_csv(
            result_file,
            index=False,
        )

        print(
            f"{dataset} seed={seed}: "
            f"FAIL final fit "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )


def build_summary(output_root):

    files = sorted(
        output_root.glob(
            "*/seed*.csv"
        )
    )

    files = [
        path
        for path in files
        if not path.name.endswith(
            "_validation.csv"
        )
    ]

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
            "No SurTree seed results found.",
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
        all_results["status"] == "PASS"
    ].copy()


    summary_rows = []


    for dataset in DATASETS:

        subset = passed[
            passed["dataset"]
            == dataset
        ]

        values = pd.to_numeric(
            subset["test_ibs"],
            errors="coerce",
        ).dropna()

        n = len(values)

        summary_rows.append({
            "dataset":
                dataset,

            "method":
                "SurTree",

            "num_seeds":
                n,

            "test_ibs_mean":
                (
                    values.mean()
                    if n
                    else np.nan
                ),

            "test_ibs_sd":
                (
                    values.std(ddof=1)
                    if n > 1
                    else np.nan
                ),

            "test_ibs_se":
                (
                    values.std(ddof=1)
                    / math.sqrt(n)
                    if n > 1
                    else np.nan
                ),
        })


    summary = pd.DataFrame(
        summary_rows
    )


    summary.to_csv(
        output_root
        / "aggregate_summary.csv",
        index=False,
    )


    print()
    print("=" * 110)
    print("SURTREE AGGREGATE")
    print("=" * 110)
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
        default=24,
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
            / "surtree_aligned"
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

            else:

                print(
                    f"{dataset} seed={seed}: "
                    "not available in this invocation",
                    flush=True,
                )


    print()
    print(
        f"Available tasks: "
        f"{len(tasks)}/50",
        flush=True,
    )

    print(
        f"Parallel workers: "
        f"{args.workers}",
        flush=True,
    )

    print(
        f"Per-fit time limit: "
        f"{args.time_limit} seconds",
        flush=True,
    )

    print()


    with ProcessPoolExecutor(
        max_workers=args.workers
    ) as pool:

        futures = [
            pool.submit(
                one_task,
                dataset,
                seed,
                str(output_root),
                args.time_limit,
            )
            for dataset, seed
            in tasks
        ]


        for future in as_completed(
            futures
        ):

            try:
                future.result()

            except Exception as exc:

                print(
                    "TASK ERROR:",
                    type(exc).__name__,
                    str(exc),
                    flush=True,
                )


    build_summary(
        output_root
    )


if __name__ == "__main__":
    main()

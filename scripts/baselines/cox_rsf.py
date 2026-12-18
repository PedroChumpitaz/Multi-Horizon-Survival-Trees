#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import RandomSurvivalForest
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.util import Surv


ROOT = Path(__file__).resolve().parents[2]

DEFAULT_OUT = ROOT / "results" / "tmlr_baselines" / "cox_rsf_aligned"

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

ROOT_CANDIDATES = {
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


def numeric_suffix(name: str) -> int:
    return int(name[1:])


def prepared_complete(path: Path) -> bool:
    required = [
        "metadata.json",
        "train_multihorizon.csv",
        "test_multihorizon.csv",
        "train_reference.csv",
        "test_reference.csv",
    ]
    return path.is_dir() and all((path / x).is_file() for x in required)


def run_complete(run_dir: Path) -> bool:
    return (
        prepared_complete(run_dir / "selection_prepared")
        and prepared_complete(run_dir / "final_prepared")
    )


def resolve_run_dir(dataset: str, seed: int) -> Path | None:
    for rel in ROOT_CANDIDATES[dataset]:
        candidate = ROOT / rel / f"seed{seed}"
        if run_complete(candidate):
            return candidate

    if dataset == "flchain":
        job_root = (
            ROOT
            / "results"
            / "multihorizon_validation"
            / "benchmark"
            / "flchain"
            / "_isolated_jobs"
        )

        candidates = list(
            job_root.glob(f"seed{seed}.*/seed{seed}")
        )

        candidates.sort(
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

        for candidate in candidates:
            if run_complete(candidate):
                return candidate

    return None


def load_prepared(path: Path) -> dict:
    with open(path / "metadata.json") as f:
        metadata = json.load(f)

    train = pd.read_csv(path / "train_multihorizon.csv")
    test = pd.read_csv(path / "test_multihorizon.csv")

    train_ref = pd.read_csv(path / "train_reference.csv")
    test_ref = pd.read_csv(path / "test_reference.csv")

    xcols = sorted(
        [c for c in train.columns if c.startswith("x")],
        key=numeric_suffix,
    )
    zcols = sorted(
        [c for c in test.columns if c.startswith("z")],
        key=numeric_suffix,
    )
    wcols = sorted(
        [c for c in test.columns if c.startswith("w")],
        key=numeric_suffix,
    )

    time_grid = np.asarray(metadata["time_grid"], dtype=float)
    time_weights = np.asarray(metadata["time_weights"], dtype=float)

    if len(zcols) != len(time_grid):
        raise ValueError(
            f"{path}: z columns ({len(zcols)}) != horizons ({len(time_grid)})"
        )

    if len(wcols) != len(time_grid):
        raise ValueError(
            f"{path}: w columns ({len(wcols)}) != horizons ({len(time_grid)})"
        )

    if len(time_weights) != len(time_grid):
        raise ValueError(
            f"{path}: time weights do not match time grid"
        )

    X_train = train[xcols].to_numpy(dtype=float)
    X_test = test[xcols].to_numpy(dtype=float)

    z_test = test[zcols].to_numpy(dtype=float)
    w_test = test[wcols].to_numpy(dtype=float)

    if len(X_train) != len(train_ref):
        raise ValueError(f"{path}: train/reference row mismatch")

    if len(X_test) != len(test_ref):
        raise ValueError(f"{path}: test/reference row mismatch")

    event_train = (
        pd.to_numeric(train_ref["event"], errors="raise")
        .to_numpy(dtype=int)
        .astype(bool)
    )

    time_train = (
        pd.to_numeric(train_ref["observed_time"], errors="raise")
        .to_numpy(dtype=float)
    )

    y_train = Surv.from_arrays(
        event=event_train,
        time=time_train,
    )

    return {
        "metadata": metadata,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "z_test": z_test,
        "w_test": w_test,
        "time_grid": time_grid,
        "time_weights": time_weights,
    }


def common_ibs(
    predictions: np.ndarray,
    z: np.ndarray,
    w: np.ndarray,
    alpha: np.ndarray,
) -> float:
    if predictions.shape != z.shape:
        raise ValueError(
            f"prediction shape {predictions.shape} != target shape {z.shape}"
        )

    weight_mass = w.sum(axis=0)

    if np.any(weight_mass <= 0):
        raise ValueError("A prediction horizon has zero IPCW mass.")

    bs = (
        w * np.square(z - predictions)
    ).sum(axis=0) / weight_mass

    return float(
        np.dot(alpha, bs) / alpha.sum()
    )


def survival_predictions(model, X: np.ndarray, grid: np.ndarray) -> np.ndarray:
    funcs = model.predict_survival_function(
        X,
        return_array=False,
    )

    pred = np.empty(
        (len(funcs), len(grid)),
        dtype=float,
    )

    for i, fn in enumerate(funcs):
        for k, tau in enumerate(grid):
            pred[i, k] = float(fn(float(tau)))

    return pred


def cox_select(selection: dict) -> tuple[float, float]:
    alphas = [
        0.0,
        1e-6,
        1e-4,
        1e-2,
        1e-1,
        1.0,
        10.0,
    ]

    results = []

    for alpha in alphas:
        try:
            scaler = StandardScaler()
            Xtr = scaler.fit_transform(selection["X_train"])
            Xva = scaler.transform(selection["X_test"])

            model = CoxPHSurvivalAnalysis(
                alpha=alpha,
                ties="breslow",
                n_iter=200,
                tol=1e-9,
            )

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(Xtr, selection["y_train"])

            pred = survival_predictions(
                model,
                Xva,
                selection["time_grid"],
            )

            ibs = common_ibs(
                pred,
                selection["z_test"],
                selection["w_test"],
                selection["time_weights"],
            )

            if np.isfinite(ibs):
                results.append((ibs, alpha))

        except Exception:
            continue

    if not results:
        raise RuntimeError("All Cox PH candidates failed.")

    results.sort(
        key=lambda x: (
            round(x[0], 12),
            -x[1],
        )
    )

    best_ibs, best_alpha = results[0]
    return float(best_alpha), float(best_ibs)


def cox_final(
    final: dict,
    alpha: float,
) -> float:
    scaler = StandardScaler()

    Xtr = scaler.fit_transform(final["X_train"])
    Xte = scaler.transform(final["X_test"])

    model = CoxPHSurvivalAnalysis(
        alpha=alpha,
        ties="breslow",
        n_iter=200,
        tol=1e-9,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(Xtr, final["y_train"])

    pred = survival_predictions(
        model,
        Xte,
        final["time_grid"],
    )

    return common_ibs(
        pred,
        final["z_test"],
        final["w_test"],
        final["time_weights"],
    )


def rsf_candidates() -> list[tuple[str | float, int]]:
    return [
        ("sqrt", 3),
        ("sqrt", 10),
        ("sqrt", 20),
        (0.5, 3),
        (0.5, 10),
        (0.5, 20),
    ]


def rsf_select(
    selection: dict,
    seed: int,
    trees: int,
    jobs: int,
) -> tuple[str | float, int, float]:
    results = []

    for max_features, min_leaf in rsf_candidates():
        model = RandomSurvivalForest(
            n_estimators=trees,
            max_depth=None,
            min_samples_split=6,
            min_samples_leaf=min_leaf,
            max_features=max_features,
            bootstrap=True,
            n_jobs=jobs,
            random_state=100000 + seed,
            low_memory=False,
        )

        model.fit(
            selection["X_train"],
            selection["y_train"],
        )

        pred = survival_predictions(
            model,
            selection["X_test"],
            selection["time_grid"],
        )

        ibs = common_ibs(
            pred,
            selection["z_test"],
            selection["w_test"],
            selection["time_weights"],
        )

        results.append(
            (
                float(ibs),
                max_features,
                int(min_leaf),
            )
        )

    results.sort(
        key=lambda x: (
            round(x[0], 12),
            -x[2],
            str(x[1]),
        )
    )

    ibs, max_features, min_leaf = results[0]

    return max_features, min_leaf, ibs


def rsf_final(
    final: dict,
    seed: int,
    trees: int,
    jobs: int,
    max_features,
    min_leaf: int,
) -> float:
    model = RandomSurvivalForest(
        n_estimators=trees,
        max_depth=None,
        min_samples_split=6,
        min_samples_leaf=min_leaf,
        max_features=max_features,
        bootstrap=True,
        n_jobs=jobs,
        random_state=100000 + seed,
        low_memory=False,
    )

    model.fit(
        final["X_train"],
        final["y_train"],
    )

    pred = survival_predictions(
        model,
        final["X_test"],
        final["time_grid"],
    )

    return common_ibs(
        pred,
        final["z_test"],
        final["w_test"],
        final["time_weights"],
    )


def one_seed(
    dataset: str,
    seed: int,
    out_root: str,
    trees: int,
    jobs: int,
    overwrite: bool,
) -> list[dict]:
    out_root = Path(out_root)

    seed_dir = out_root / dataset
    seed_dir.mkdir(parents=True, exist_ok=True)

    output = seed_dir / f"seed{seed}.csv"

    if output.is_file() and not overwrite:
        existing = pd.read_csv(output)

        passed = set(
            existing.loc[
                existing["status"] == "PASS",
                "method",
            ].astype(str)
        )

        if {"Cox", "RSF"}.issubset(passed):
            print(
                f"{dataset} seed={seed}: already complete",
                flush=True,
            )
            return existing.to_dict("records")

    run_dir = resolve_run_dir(dataset, seed)

    if run_dir is None:
        print(
            f"{dataset} seed={seed}: SKIP — prepared split not available yet",
            flush=True,
        )
        return []

    selection = load_prepared(
        run_dir / "selection_prepared"
    )
    final = load_prepared(
        run_dir / "final_prepared"
    )

    if not np.allclose(
        selection["time_grid"],
        final["time_grid"],
        rtol=0,
        atol=1e-12,
    ):
        raise RuntimeError(
            f"{dataset} seed={seed}: selection/final grids differ"
        )

    if not np.allclose(
        selection["time_weights"],
        final["time_weights"],
        rtol=0,
        atol=1e-12,
    ):
        raise RuntimeError(
            f"{dataset} seed={seed}: selection/final integration weights differ"
        )

    rows = []

    t0 = time.perf_counter()

    try:
        alpha, val_ibs = cox_select(selection)
        test_ibs = cox_final(final, alpha)

        rows.append(
            {
                "dataset": dataset,
                "seed": seed,
                "method": "Cox",
                "status": "PASS",
                "validation_ibs": val_ibs,
                "test_ibs": test_ibs,
                "cox_alpha": alpha,
                "rsf_max_features": "",
                "rsf_min_samples_leaf": "",
                "rsf_trees": "",
                "source_run": str(run_dir),
                "wall_seconds": time.perf_counter() - t0,
                "message": "",
            }
        )

    except Exception as exc:
        rows.append(
            {
                "dataset": dataset,
                "seed": seed,
                "method": "Cox",
                "status": "FAIL",
                "validation_ibs": np.nan,
                "test_ibs": np.nan,
                "cox_alpha": np.nan,
                "rsf_max_features": "",
                "rsf_min_samples_leaf": "",
                "rsf_trees": "",
                "source_run": str(run_dir),
                "wall_seconds": time.perf_counter() - t0,
                "message": f"{type(exc).__name__}: {exc}",
            }
        )

    t0 = time.perf_counter()

    try:
        max_features, min_leaf, val_ibs = rsf_select(
            selection,
            seed=seed,
            trees=trees,
            jobs=jobs,
        )

        test_ibs = rsf_final(
            final,
            seed=seed,
            trees=trees,
            jobs=jobs,
            max_features=max_features,
            min_leaf=min_leaf,
        )

        rows.append(
            {
                "dataset": dataset,
                "seed": seed,
                "method": "RSF",
                "status": "PASS",
                "validation_ibs": val_ibs,
                "test_ibs": test_ibs,
                "cox_alpha": "",
                "rsf_max_features": str(max_features),
                "rsf_min_samples_leaf": min_leaf,
                "rsf_trees": trees,
                "source_run": str(run_dir),
                "wall_seconds": time.perf_counter() - t0,
                "message": "",
            }
        )

    except Exception as exc:
        rows.append(
            {
                "dataset": dataset,
                "seed": seed,
                "method": "RSF",
                "status": "FAIL",
                "validation_ibs": np.nan,
                "test_ibs": np.nan,
                "cox_alpha": "",
                "rsf_max_features": "",
                "rsf_min_samples_leaf": "",
                "rsf_trees": trees,
                "source_run": str(run_dir),
                "wall_seconds": time.perf_counter() - t0,
                "message": f"{type(exc).__name__}: {exc}",
            }
        )

    frame = pd.DataFrame(rows)

    tmp = output.with_suffix(".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(output)

    status = ", ".join(
        f"{r['method']}={r['status']}"
        for r in rows
    )

    print(
        f"{dataset} seed={seed}: {status}",
        flush=True,
    )

    return rows


def build_aggregate(out_root: Path) -> None:
    files = sorted(
        out_root.glob("*/seed*.csv")
    )

    if not files:
        print("No completed baseline files yet.", flush=True)
        return

    frames = []

    for path in files:
        try:
            frames.append(pd.read_csv(path))
        except Exception:
            pass

    if not frames:
        return

    all_results = pd.concat(
        frames,
        ignore_index=True,
    )

    all_results.to_csv(
        out_root / "all_seed_results.csv",
        index=False,
    )

    passed = all_results[
        all_results["status"] == "PASS"
    ].copy()

    aggregate_rows = []

    for (dataset, method), g in passed.groupby(
        ["dataset", "method"]
    ):
        x = pd.to_numeric(
            g["test_ibs"],
            errors="coerce",
        ).dropna()

        n = len(x)

        aggregate_rows.append(
            {
                "dataset": dataset,
                "method": method,
                "num_seeds": n,
                "test_ibs_mean": x.mean() if n else np.nan,
                "test_ibs_sd": (
                    x.std(ddof=1)
                    if n > 1
                    else np.nan
                ),
                "test_ibs_se": (
                    x.std(ddof=1) / math.sqrt(n)
                    if n > 1
                    else np.nan
                ),
            }
        )

    aggregate = pd.DataFrame(
        aggregate_rows
    ).sort_values(
        ["dataset", "method"]
    )

    aggregate.to_csv(
        out_root / "aggregate_summary.csv",
        index=False,
    )

    table = []

    for dataset in DATASETS:
        row = {"dataset": dataset}

        for method in ["Cox", "RSF"]:
            match = aggregate[
                (aggregate["dataset"] == dataset)
                & (aggregate["method"] == method)
            ]

            if match.empty:
                row[f"{method}_mean"] = np.nan
                row[f"{method}_se"] = np.nan
                row[f"{method}_n"] = 0
            else:
                rec = match.iloc[0]
                row[f"{method}_mean"] = rec["test_ibs_mean"]
                row[f"{method}_se"] = rec["test_ibs_se"]
                row[f"{method}_n"] = int(rec["num_seeds"])

        table.append(row)

    pd.DataFrame(table).to_csv(
        out_root / "benchmark_ibs_partial.csv",
        index=False,
    )

    print()
    print("=" * 110)
    print("CURRENT COX / RSF AGGREGATE")
    print("=" * 110)
    print(aggregate.to_string(index=False))
    print(flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--workers",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--rsf-jobs",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--rsf-trees",
        type=int,
        default=500,
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )
    parser.add_argument(
        "--out-root",
        default=str(DEFAULT_OUT),
    )

    args = parser.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    tasks = []

    for dataset in DATASETS:
        for seed in SEEDS:
            if resolve_run_dir(dataset, seed) is not None:
                tasks.append(
                    (dataset, seed)
                )
            else:
                print(
                    f"{dataset} seed={seed}: prepared data not yet available; skipping this invocation",
                    flush=True,
                )

    print()
    print(
        f"Available dataset-seed tasks: {len(tasks)}/50",
        flush=True,
    )
    print(
        f"Parallel workers: {args.workers}",
        flush=True,
    )
    print(
        f"RSF threads per task: {args.rsf_jobs}",
        flush=True,
    )
    print(
        f"RSF trees: {args.rsf_trees}",
        flush=True,
    )
    print()

    futures = []

    with ProcessPoolExecutor(
        max_workers=args.workers
    ) as executor:

        for dataset, seed in tasks:
            futures.append(
                executor.submit(
                    one_seed,
                    dataset,
                    seed,
                    str(out_root),
                    args.rsf_trees,
                    args.rsf_jobs,
                    args.overwrite,
                )
            )

        for future in as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                print(
                    f"TASK ERROR: {type(exc).__name__}: {exc}",
                    flush=True,
                )

    build_aggregate(out_root)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from osst.model.osst import OSST


def numbered(columns, prefix):
    return sorted(
        [c for c in columns if c.startswith(prefix)],
        key=lambda c: int(c[len(prefix):]),
    )


def load_prepared(path: Path):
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

    xcols = numbered(train.columns, "x")
    zcols = numbered(test.columns, "z")
    wcols = numbered(test.columns, "w")

    X_train = pd.DataFrame(
        train[xcols].to_numpy(dtype=float),
        columns=xcols,
    )

    X_test = pd.DataFrame(
        test[xcols].to_numpy(dtype=float),
        columns=xcols,
    )

    event = pd.DataFrame(
        pd.to_numeric(
            train_reference["event"],
            errors="raise",
        ).to_numpy(dtype=int)
    )

    observed_time = pd.DataFrame(
        pd.to_numeric(
            train_reference["observed_time"],
            errors="raise",
        ).to_numpy(dtype=float)
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "event": event,
        "time": observed_time,
        "z": test[zcols].to_numpy(dtype=float),
        "w": test[wcols].to_numpy(dtype=float),
        "grid": np.asarray(
            metadata["time_grid"],
            dtype=float,
        ),
        "alpha": np.asarray(
            metadata["time_weights"],
            dtype=float,
        ),
    }


def common_ibs(pred, z, w, alpha):
    pred = np.asarray(pred, dtype=float)

    if pred.shape != z.shape:
        raise RuntimeError(
            f"prediction shape {pred.shape} != target shape {z.shape}"
        )

    mass = w.sum(axis=0)

    if np.any(mass <= 0):
        raise RuntimeError(
            "zero IPCW mass at one or more horizons"
        )

    bs = (
        w * np.square(z - pred)
    ).sum(axis=0) / mass

    return float(
        np.dot(alpha, bs)
        / alpha.sum()
    )


def survival_predictions(model, X, grid):
    funcs = model.predict_survival_function(X)

    pred = np.empty(
        (len(X), len(grid)),
        dtype=float,
    )

    for i, func in enumerate(funcs):
        values = np.asarray(
            func(grid),
            dtype=float,
        )

        if values.shape != (len(grid),):
            raise RuntimeError(
                f"unexpected survival output shape {values.shape}"
            )

        pred[i, :] = values

    return pred


def atomic_json(path: Path, payload):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    tmp = path.with_suffix(
        path.suffix + ".tmp"
    )

    with open(tmp, "w") as handle:
        json.dump(
            payload,
            handle,
            indent=2,
        )

    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--prepared-dir",
        required=True,
    )

    parser.add_argument(
        "--regularization",
        required=True,
        type=float,
    )

    parser.add_argument(
        "--min-leaf",
        required=True,
        type=int,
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
        "--result-json",
        required=True,
    )

    args = parser.parse_args()

    prepared = Path(
        args.prepared_dir
    )

    result_json = Path(
        args.result_json
    )

    data = load_prepared(
        prepared
    )

    config = {
        "look_ahead": True,
        "diagnostics": False,
        "verbose": False,

        "regularization":
            float(args.regularization),

        "uncertainty_tolerance":
            0.0,

        "upperbound":
            0.0,

        "depth_budget":
            3,

        "minimum_captured_points":
            int(args.min_leaf),

        "bucketize":
            False,

        "number_of_buckets":
            0,

        "precision_limit":
            0,

        "model_limit":
            1,

        "warm_LB":
            False,

        "path_to_labels":
            "",

        "worker_limit":
            int(args.osst_workers),

        "time_limit":
            float(args.time_limit),
    }

    started = time.perf_counter()

    model = OSST(config)

    model.fit(
        data["X_train"],
        data["event"],
        data["time"],
    )

    fit_seconds = (
        time.perf_counter()
        - started
    )

    pred = survival_predictions(
        model,
        data["X_test"],
        data["grid"],
    )

    score = common_ibs(
        pred,
        data["z"],
        data["w"],
        data["alpha"],
    )

    payload = {
        "status":
            "PASS",

        "regularization":
            float(args.regularization),

        "ibs":
            float(score),

        "leaves":
            int(model.leaves()),

        "nodes":
            int(model.nodes()),

        "fit_seconds":
            float(fit_seconds),

        "n_train":
            int(len(data["X_train"])),

        "n_evaluation":
            int(len(data["X_test"])),

        "prepared_dir":
            str(prepared),
    }

    atomic_json(
        result_json,
        payload,
    )

    print(
        json.dumps(payload),
        flush=True,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3

from __future__ import annotations

import importlib.util
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t


ROOT = Path(__file__).resolve().parents[2]

OUT = (
    ROOT
    / "results"
    / "conditional_ipcw"
)

CONFIRM = (
    ROOT
    / "results"
    / "simulation"
    / "confirmatory"
    / "replicates"
)

BASE_SCRIPT = (
    ROOT
    / "scripts"
    / "sim/conditional.py"
)

BATCH = OUT / "batch40"

REPS = list(range(1, 41))

ARMS = [
    "marginal_km",
    "conditional_estimated",
    "conditional_oracle",
]


def load_module():
    spec = importlib.util.spec_from_file_location(
        "conditional_ipcw_sensitivity",
        BASE_SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Cannot import {BASE_SCRIPT}"
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def target_rep(i: int) -> Path:
    return (
        CONFIRM
        / (
            "S1_n1000_c50_strong_"
            f"confirmatory_r{i:03d}"
        )
    )


def result_dir(i: int) -> Path:
    if i == 1:
        return OUT / "replicate_r001"

    return (
        BATCH
        / "replicates"
        / f"r{i:03d}"
    )


def summary_path(i: int) -> Path:
    return (
        result_dir(i)
        / "replicate_summary.csv"
    )


def manifest_path(i: int) -> Path:
    return (
        result_dir(i)
        / "REPLICATE_MANIFEST.json"
    )


def complete(i: int) -> bool:

    sp = summary_path(i)
    mp = manifest_path(i)

    if not sp.is_file() or not mp.is_file():
        return False

    try:
        df = pd.read_csv(sp)
        manifest = json.loads(
            mp.read_text()
        )
    except Exception:
        return False

    if manifest.get("status") != "REPLICATE_PASS":
        return False

    if df["arm"].tolist() != ARMS:
        return False

    if len(df) != 3:
        return False

    cert = (
        df["optimality_certified"]
        .astype(str)
        .str.lower()
        .isin(["true", "1"])
        .all()
    )

    if not bool(cert):
        return False

    required_numeric = [
        "selected_lambda",
        "final_lambda",
        "validation_ibs",
        "test_ibs",
        "oracle_ise",
        "num_splits",
    ]

    for col in required_numeric:
        vals = pd.to_numeric(
            df[col],
            errors="coerce",
        )

        if vals.isna().any():
            return False

    return True


def validate_inputs():

    missing = []

    for i in REPS:

        rep = target_rep(i)

        required = [
            rep / "dataset" / "observed.csv",
            rep / "dataset" / "oracle.csv",
            (
                rep
                / "validation"
                / "splits"
                / "split_manifest.json"
            ),
            (
                rep
                / "validation"
                / "experiment.json"
            ),
        ]

        if not all(p.is_file() for p in required):
            missing.append(i)

    if missing:
        raise RuntimeError(
            "Incomplete target replicates: "
            f"{missing}"
        )

    if not complete(1):
        raise RuntimeError(
            "r001 replicate is not complete/certified."
        )

    print(
        "TARGET INPUT CONTRACT: "
        "40/40 complete"
    )

    print(
        "r001 completed replicate: PASS"
    )


def write_aggregates():

    frames = []

    complete_reps = []

    for i in REPS:

        if not complete(i):
            continue

        df = pd.read_csv(
            summary_path(i)
        )

        df.insert(
            0,
            "replicate",
            i,
        )

        df.insert(
            1,
            "censor_seed",
            9750000 + i,
        )

        frames.append(df)

        complete_reps.append(i)

    if not frames:
        return

    all_results = pd.concat(
        frames,
        ignore_index=True,
    )

    all_results.to_csv(
        BATCH
        / "all_replicate_results.csv",
        index=False,
    )


    arm_rows = []

    for arm, group in all_results.groupby(
        "arm",
        sort=False,
    ):

        x = group[
            "oracle_ise"
        ].to_numpy(float)

        n = len(x)

        mean = float(np.mean(x))

        sd = (
            float(np.std(x, ddof=1))
            if n > 1
            else float("nan")
        )

        se = (
            sd / math.sqrt(n)
            if n > 1
            else float("nan")
        )

        arm_rows.append(
            {
                "arm": arm,
                "n": n,
                "oracle_ise_mean": mean,
                "oracle_ise_sd": sd,
                "oracle_ise_se": se,
                "selected_lambda_mean":
                    float(
                        group[
                            "selected_lambda"
                        ].mean()
                    ),
                "num_splits_mean":
                    float(
                        group[
                            "num_splits"
                        ].mean()
                    ),
                "optimality_rate":
                    float(
                        group[
                            "optimality_certified"
                        ]
                        .astype(str)
                        .str.lower()
                        .isin(["true", "1"])
                        .mean()
                    ),
            }
        )

    pd.DataFrame(
        arm_rows
    ).to_csv(
        BATCH
        / "aggregate_by_arm.csv",
        index=False,
    )


    wide = all_results.pivot(
        index="replicate",
        columns="arm",
        values="oracle_ise",
    )

    paired = pd.DataFrame(
        index=wide.index
    )

    paired[
        "estimated_minus_marginal"
    ] = (
        wide["conditional_estimated"]
        - wide["marginal_km"]
    )

    paired[
        "oracle_minus_marginal"
    ] = (
        wide["conditional_oracle"]
        - wide["marginal_km"]
    )

    paired[
        "estimated_minus_oracle"
    ] = (
        wide["conditional_estimated"]
        - wide["conditional_oracle"]
    )

    paired.reset_index().to_csv(
        BATCH
        / "paired_oracle_ise_differences.csv",
        index=False,
    )

    paired_rows = []

    for name in [
        "estimated_minus_marginal",
        "oracle_minus_marginal",
        "estimated_minus_oracle",
    ]:

        x = paired[
            name
        ].dropna().to_numpy(float)

        n = len(x)

        mean = float(np.mean(x))

        sd = (
            float(np.std(x, ddof=1))
            if n > 1
            else float("nan")
        )

        se = (
            sd / math.sqrt(n)
            if n > 1
            else float("nan")
        )

        if n > 1:
            crit = float(
                student_t.ppf(
                    0.975,
                    df=n - 1,
                )
            )

            ci_low = mean - crit * se
            ci_high = mean + crit * se
        else:
            ci_low = float("nan")
            ci_high = float("nan")

        paired_rows.append(
            {
                "contrast": name,
                "n": n,
                "mean_difference": mean,
                "sd_difference": sd,
                "se_difference": se,
                "ci95_low": ci_low,
                "ci95_high": ci_high,
                "fraction_negative":
                    float(np.mean(x < 0.0)),
            }
        )

    pd.DataFrame(
        paired_rows
    ).to_csv(
        BATCH
        / "paired_summary.csv",
        index=False,
    )

    progress = {
        "complete_replicates":
            complete_reps,
        "n_complete":
            len(complete_reps),
        "n_target": 40,
        "remaining":
            [
                i
                for i in REPS
                if i not in complete_reps
            ],
    }

    (
        BATCH / "progress.json"
    ).write_text(
        json.dumps(
            progress,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )

    print()
    print(
        f"AGGREGATE UPDATED: "
        f"{len(complete_reps)}/40"
    )

    if len(complete_reps) >= 2:
        print()
        print(
            pd.read_csv(
                BATCH
                / "paired_summary.csv"
            ).to_string(index=False)
        )


def main():

    BATCH.mkdir(
        parents=True,
        exist_ok=True,
    )

    validate_inputs()

    write_aggregates()

    module = load_module()

    for i in range(2, 41):

        print()
        print("=" * 100)
        print(
            f"REPLICATE r{i:03d} "
            f"[{i}/40]"
        )
        print("=" * 100)

        if complete(i):
            print(
                f"r{i:03d}: already complete "
                "— SKIP"
            )

            write_aggregates()

            continue

        rep = target_rep(i)

        out = result_dir(i)

        censor_seed = (
            9750000 + i
        )

        print(
            f"target       = {rep}"
        )

        print(
            f"output       = {out}"
        )

        print(
            f"censor seed  = {censor_seed}"
        )

        module.TARGET_REP = rep
        module.REPLICATE = out
        module.NEW_CENSOR_SEED = (
            censor_seed
        )

        try:
            module.main()

        except Exception:

            fail = (
                BATCH
                / f"FAILED_r{i:03d}.txt"
            )

            fail.write_text(
                traceback.format_exc()
            )

            print()
            print(
                f"REPLICATE r{i:03d}: FAIL"
            )

            print(
                f"failure log = {fail}"
            )

            write_aggregates()

            raise

        if not complete(i):
            raise RuntimeError(
                f"r{i:03d} finished but "
                "completeness gate failed."
            )

        print()
        print(
            f"REPLICATE r{i:03d}: PASS"
        )

        write_aggregates()

    write_aggregates()

    print()
    print("=" * 100)
    print(
        "CONDITIONAL IPCW 40-REPLICATE "
        "SENSITIVITY COMPLETE"
    )
    print("=" * 100)

    print()
    print(
        pd.read_csv(
            BATCH
            / "aggregate_by_arm.csv"
        ).to_string(index=False)
    )

    print()
    print(
        pd.read_csv(
            BATCH
            / "paired_summary.csv"
        ).to_string(index=False)
    )

    print()
    print(
        "STATUS: BATCH40_COMPLETE"
    )


if __name__ == "__main__":
    main()

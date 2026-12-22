#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path.cwd()

FROZEN_ROOT = (
    ROOT
    / "results"
    / "finance_application"
    / "freddie2012_cohort"
)

OUTPUT_ROOT = (
    ROOT
    / "results"
    / "finance_application"
    / "freddie2012_proposed"
)

PREPARER = ROOT / "scripts" / "core/ipcw.py"
RUNNER = ROOT / "scripts" / "core/train.py"
SOLVER = ROOT / "build" / "survtree"

FREEZE = ROOT / "configs" / "freddie2012_protocol.json"

CANONICAL = (
    FROZEN_ROOT
    / "freddie2012_cohort.csv.gz"
)

EXPECTED_FREEZE_SHA = (
    "cb8da96f23e5a6b163a53182f602c540"
    "6c209b694ae46b7c4452bf2e480783b5"
)

EXPECTED_CANONICAL_SHA = (
    "243ff670a7baa01d10321b513ed4d5a53"
    "ef29074111a2ef576d9ece43c7c5e2b"
)

NUMERIC = [
    "classic_fico",
    "mi_percentage",
    "original_cltv",
    "original_upb",
    "original_interest_rate",
    "original_loan_term",
    "num_borrowers",
]

CATEGORICAL = [
    "occupancy_status",
    "channel",
    "property_type",
    "loan_purpose",
    "harp_indicator",
]

TIME_GRID = [
    6.0,
    12.0,
    24.0,
    36.0,
    48.0,
    60.0,
]

LAMBDA_GRID = [
    0.0,
    1.0,
    2.0,
    5.0,
    10.0,
    20.0,
    40.0,
]

SELECTION_TOLERANCE = 1e-12
MIN_LEAF = 1000
DEPTH = 2


def sha256(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def run_stream(cmd, log_path: Path):
    log_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("$ " + " ".join(map(str, cmd)))
    print()

    env = dict(**__import__("os").environ)

    env.update({
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PYTHONUNBUFFERED": "1",
    })

    with log_path.open("w") as log:

        proc = subprocess.Popen(
            list(map(str, cmd)),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )

        assert proc.stdout is not None

        for line in proc.stdout:
            print(
                line,
                end="",
                flush=True,
            )
            log.write(line)
            log.flush()

        rc = proc.wait()

    if rc != 0:
        raise RuntimeError(
            f"Command failed with return code {rc}: "
            + " ".join(map(str, cmd))
        )


def validate_raw(
    frame: pd.DataFrame,
    name: str,
):
    if "loan_id" not in frame:
        raise RuntimeError(
            f"{name}: loan_id missing"
        )

    t = pd.to_numeric(
        frame["time"],
        errors="raise",
    )

    e = pd.to_numeric(
        frame["event"],
        errors="raise",
    ).astype(int)

    if not np.all(
        np.isin(
            e.to_numpy(),
            [0, 1],
        )
    ):
        raise RuntimeError(
            f"{name}: event is not binary"
        )

    if (t <= 0).any():
        raise RuntimeError(
            f"{name}: nonpositive time remains"
        )

    if frame[
        "loan_id"
    ].astype(str).duplicated().any():
        raise RuntimeError(
            f"{name}: duplicate loan IDs"
        )


def encode_pair(
    fit: pd.DataFrame,
    apply: pd.DataFrame,
):
    fit = fit.copy()
    apply = apply.copy()

    medians = {}

    for col in NUMERIC:

        a = pd.to_numeric(
            fit[col],
            errors="coerce",
        )

        b = pd.to_numeric(
            apply[col],
            errors="coerce",
        )

        med = float(
            a.median()
        )

        if not math.isfinite(med):
            raise RuntimeError(
                f"Invalid median: {col}"
            )

        medians[col] = med

        fit[col] = a.fillna(med)
        apply[col] = b.fillna(med)

    encoded_features = list(NUMERIC)
    categorical_record = {}

    for col in CATEGORICAL:

        a = (
            fit[col]
            .astype(str)
            .str.strip()
        )

        b = (
            apply[col]
            .astype(str)
            .str.strip()
        )

        categories = sorted(
            a.unique().tolist()
        )

        if len(categories) < 2:
            raise RuntimeError(
                f"{col}: fewer than two fitting levels"
            )

        unseen = sorted(
            set(b.unique())
            - set(categories)
        )

        if len(categories) == 2:
            levels = [
                categories[-1]
            ]
        else:
            levels = categories

        categorical_record[col] = {
            "fit_categories": categories,
            "encoded_levels": levels,
            "apply_unseen_levels": unseen,
        }

        for level in levels:

            output_col = (
                f"{col}__{level}"
            )

            fit[output_col] = (
                a == level
            ).astype(float)

            apply[output_col] = (
                b == level
            ).astype(float)

            encoded_features.append(
                output_col
            )

    keep = (
        ["loan_id", "time", "event"]
        + encoded_features
    )

    fit_out = fit[keep].copy()
    apply_out = apply[keep].copy()

    for name, frame in [
        ("fit", fit_out),
        ("apply", apply_out),
    ]:
        if frame.isna().any().any():

            bad = (
                frame.isna()
                .sum()
            )

            bad = bad[
                bad > 0
            ].to_dict()

            raise RuntimeError(
                f"{name}: missing values remain: {bad}"
            )

    meta = {
        "numeric_medians": medians,
        "categorical_encoding": categorical_record,
        "encoded_features": encoded_features,
        "encoded_feature_count": len(encoded_features),
        "solver_feature_map": {
            f"x{i}": feature
            for i, feature
            in enumerate(encoded_features)
        },
    }

    return (
        fit_out,
        apply_out,
        meta,
    )


def prepare_multihorizon(
    fit_path: Path,
    apply_path: Path,
    prepared_dir: Path,
    features,
    log_path: Path,
):
    if prepared_dir.exists():
        shutil.rmtree(
            prepared_dir
        )

    feature_arg = ",".join(
        features
    )

    grid_arg = ",".join(
        f"{x:g}"
        for x in TIME_GRID
    )

    cmd = [
        sys.executable,
        PREPARER,
        "--input",
        fit_path,
        "--test-input",
        apply_path,
        "--output-dir",
        prepared_dir,
        "--time-col",
        "time",
        "--event-col",
        "event",
        "--id-col",
        "loan_id",
        "--feature-cols",
        feature_arg,
        "--time-grid",
        grid_arg,
        "--time-weighting",
        "trapezoid",
        "--missing-policy",
        "error",
        "--small-g-policy",
        "error",
        "--min-censor-survival",
        "1e-6",
        "--max-ipcw-weight",
        "0",
        "--overwrite",
    ]

    run_stream(
        cmd,
        log_path,
    )


def validate_prepared(
    prepared_dir: Path,
    expected_fit_n: int,
    expected_apply_n: int,
):
    meta = json.loads(
        (
            prepared_dir
            / "metadata.json"
        ).read_text()
    )

    if int(
        meta["n_train"]
    ) != expected_fit_n:
        raise RuntimeError(
            "Prepared fitting N mismatch"
        )

    if int(
        meta["n_test"]
    ) != expected_apply_n:
        raise RuntimeError(
            "Prepared apply N mismatch"
        )

    grid = [
        float(x)
        for x in meta["time_grid"]
    ]

    if grid != TIME_GRID:
        raise RuntimeError(
            f"Wrong horizon grid: {grid}"
        )

    for filename in [
        "train_multihorizon.csv",
        "test_multihorizon.csv",
    ]:
        df = pd.read_csv(
            prepared_dir
            / filename
        )

        wcols = [
            c
            for c in df.columns
            if c.startswith("w")
        ]

        w = df[
            wcols
        ].to_numpy(
            dtype=float
        )

        if not np.isfinite(w).all():
            raise RuntimeError(
                f"{filename}: nonfinite IPCW"
            )

        if not np.allclose(
            w,
            1.0,
            atol=1e-12,
            rtol=0.0,
        ):
            raise RuntimeError(
                f"{filename}: IPCW values differ from 1"
            )


def run_models(
    prepared_dir: Path,
    output_dir: Path,
    lambdas,
    log_path: Path,
):
    if output_dir.exists():
        shutil.rmtree(
            output_dir
        )

    lambda_arg = ",".join(
        f"{x:.17g}"
        for x in lambdas
    )

    cmd = [
        sys.executable,
        RUNNER,
        "--prepared-dir",
        prepared_dir,
        "--solver",
        SOLVER,
        "--output-dir",
        output_dir,
        "--depth",
        str(DEPTH),
        "--backend",
        "cuda",
        "--lambda-values",
        lambda_arg,
        "--methods",
        "shared-monotone",
        "--min-samples-leaf",
        str(MIN_LEAF),
        "--min-weight-leaf",
        "0",
        "--timeout-seconds",
        "3600",
        "--overwrite",
        "--verbose",
    ]

    run_stream(
        cmd,
        log_path,
    )


def bool_value(x):
    return str(x).strip().lower() in {
        "true",
        "1",
        "yes",
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        required=True,
        type=int,
        choices=[1, 2, 3, 4, 5],
    )

    args = parser.parse_args()

    seed = args.seed

    print("=" * 120)
    print(
        f"FREDDIE PROPOSED — SEED {seed}"
    )
    print("=" * 120)


    actual_freeze_sha = sha256(
        FREEZE
    )

    actual_canonical_sha = sha256(
        CANONICAL
    )

    print(
        "freeze SHA256:",
        actual_freeze_sha,
    )

    print(
        "canonical SHA256:",
        actual_canonical_sha,
    )

    from cohort import check
    check(FREEZE, CANONICAL)

    split_root = (
        FROZEN_ROOT
        / "splits"
        / f"seed{seed}"
    )

    seed_root = (
        OUTPUT_ROOT
        / f"seed{seed}"
    )

    seed_root.mkdir(
        parents=True,
        exist_ok=True,
    )


    print()
    print("=" * 120)
    print("SELECTION — TRAIN -> VALIDATION")
    print("=" * 120)

    train = pd.read_csv(
        split_root
        / "train_raw.csv.gz"
    )

    validation = pd.read_csv(
        split_root
        / "validation_raw.csv.gz"
    )

    validate_raw(
        train,
        "train",
    )

    validate_raw(
        validation,
        "validation",
    )

    if len(train) != 29992:
        raise RuntimeError(
            f"Unexpected train N: {len(train)}"
        )

    if len(validation) != 9997:
        raise RuntimeError(
            f"Unexpected validation N: {len(validation)}"
        )

    overlap = (
        set(
            train["loan_id"]
            .astype(str)
        )
        &
        set(
            validation["loan_id"]
            .astype(str)
        )
    )

    if overlap:
        raise RuntimeError(
            "Train/validation ID overlap."
        )

    print(
        "train:",
        len(train),
        "events:",
        int(train["event"].sum()),
    )

    print(
        "validation:",
        len(validation),
        "events:",
        int(validation["event"].sum()),
    )

    selection_encoded = (
        seed_root
        / "selection_encoded"
    )

    if selection_encoded.exists():
        shutil.rmtree(
            selection_encoded
        )

    selection_encoded.mkdir(
        parents=True
    )

    train_enc, val_enc, selection_meta = (
        encode_pair(
            train,
            validation,
        )
    )

    train_enc_path = (
        selection_encoded
        / "train_encoded.csv"
    )

    val_enc_path = (
        selection_encoded
        / "validation_encoded.csv"
    )

    train_enc.to_csv(
        train_enc_path,
        index=False,
    )

    val_enc.to_csv(
        val_enc_path,
        index=False,
    )

    selection_meta.update({
        "seed": seed,
        "schema_version": 2,
        "stage": "selection",
        "preprocessing_fit_on": "train only",
        "test_split_used": False,
        "n_train": len(train_enc),
        "n_validation": len(val_enc),
    })

    (
        selection_encoded
        / "feature_map.json"
    ).write_text(
        json.dumps(
            selection_meta,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )

    selection_prepared = (
        seed_root
        / "selection_prepared"
    )

    prepare_multihorizon(
        train_enc_path,
        val_enc_path,
        selection_prepared,
        selection_meta[
            "encoded_features"
        ],
        seed_root
        / "selection_prepare.log",
    )

    validate_prepared(
        selection_prepared,
        29992,
        9997,
    )

    selection_runs = (
        seed_root
        / "selection_runs"
    )

    run_models(
        selection_prepared,
        selection_runs,
        LAMBDA_GRID,
        seed_root
        / "selection_run.log",
    )

    selection_summary = pd.read_csv(
        selection_runs
        / "summary.csv"
    )

    if len(selection_summary) != 7:
        raise RuntimeError(
            f"Expected 7 selection rows; "
            f"found {len(selection_summary)}"
        )

    selection_summary[
        "lambda"
    ] = pd.to_numeric(
        selection_summary[
            "lambda"
        ],
        errors="raise",
    )

    selection_summary[
        "test_ibs"
    ] = pd.to_numeric(
        selection_summary[
            "test_ibs"
        ],
        errors="raise",
    )

    certified = selection_summary[
        "global_optimality_certified"
    ].map(bool_value)

    if not certified.all():
        bad = selection_summary.loc[
            ~certified,
            [
                "lambda",
                "global_optimality_certified",
            ],
        ]

        raise RuntimeError(
            "At least one selection solution "
            f"is not globally certified:\n{bad}"
        )

    best_validation_ibs = float(
        selection_summary[
            "test_ibs"
        ].min()
    )

    ties = selection_summary.loc[
        selection_summary[
            "test_ibs"
        ]
        <= (
            best_validation_ibs
            + SELECTION_TOLERANCE
        )
    ].copy()

    selected = (
        ties
        .sort_values(
            "lambda",
            ascending=False,
        )
        .iloc[0]
    )

    selected_lambda = float(
        selected[
            "lambda"
        ]
    )

    print()
    print(
        selection_summary[
            [
                "lambda",
                "train_ibs",
                "test_ibs",
                "num_splits",
                "global_optimality_certified",
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print(
        "selected_lambda:",
        selected_lambda,
    )

    print(
        "validation_ibs:",
        best_validation_ibs,
    )

    print(
        "selected_num_splits:",
        int(
            selected[
                "num_splits"
            ]
        ),
    )

    selection_choice = {
        "seed": seed,
        "schema_version": 2,
        "method": "Proposed",
        "selected_lambda": selected_lambda,
        "validation_ibs": best_validation_ibs,
        "selection_tolerance": SELECTION_TOLERANCE,
        "tie_break": (
            "largest lambda among "
            "validation-IBS ties"
        ),
        "selected_num_splits": int(
            selected["num_splits"]
        ),
        "selection_global_optimality_certified": True,
        "test_split_used": False,
    }

    (
        seed_root
        / "selection_choice.json"
    ).write_text(
        json.dumps(
            selection_choice,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


    print()
    print("=" * 120)
    print(
        "FINAL REFIT — TRAIN+VALIDATION -> TEST"
    )
    print("=" * 120)

    test = pd.read_csv(
        split_root
        / "test_raw.csv.gz"
    )

    validate_raw(
        test,
        "test",
    )

    if len(test) != 9998:
        raise RuntimeError(
            f"Unexpected test N: {len(test)}"
        )

    trainval = pd.concat(
        [
            train,
            validation,
        ],
        ignore_index=True,
    )

    if len(trainval) != 39989:
        raise RuntimeError(
            f"Unexpected train+validation N: "
            f"{len(trainval)}"
        )

    overlap = (
        set(
            trainval["loan_id"]
            .astype(str)
        )
        &
        set(
            test["loan_id"]
            .astype(str)
        )
    )

    if overlap:
        raise RuntimeError(
            "Train+validation/test overlap."
        )

    final_encoded = (
        seed_root
        / "final_encoded"
    )

    if final_encoded.exists():
        shutil.rmtree(
            final_encoded
        )

    final_encoded.mkdir(
        parents=True
    )

    trainval_enc, test_enc, final_meta = (
        encode_pair(
            trainval,
            test,
        )
    )

    trainval_enc_path = (
        final_encoded
        / "train_validation_encoded.csv"
    )

    test_enc_path = (
        final_encoded
        / "test_encoded.csv"
    )

    trainval_enc.to_csv(
        trainval_enc_path,
        index=False,
    )

    test_enc.to_csv(
        test_enc_path,
        index=False,
    )

    final_meta.update({
        "seed": seed,
        "schema_version": 2,
        "stage": "final_refit",
        "preprocessing_fit_on": (
            "train+validation only"
        ),
        "n_train_validation":
            len(trainval_enc),
        "n_test":
            len(test_enc),
        "selected_validation_lambda":
            selected_lambda,
    })

    (
        final_encoded
        / "feature_map.json"
    ).write_text(
        json.dumps(
            final_meta,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )

    final_prepared = (
        seed_root
        / "final_prepared"
    )

    prepare_multihorizon(
        trainval_enc_path,
        test_enc_path,
        final_prepared,
        final_meta[
            "encoded_features"
        ],
        seed_root
        / "final_prepare.log",
    )

    validate_prepared(
        final_prepared,
        39989,
        9998,
    )

    sys.path.insert(
        0,
        str(
            (
                ROOT
                / "scripts/core"
            ).resolve()
        ),
    )

    from validate import integrated_weight_mass

    selection_mass = float(
        integrated_weight_mass(
            selection_prepared
        )
    )

    final_mass = float(
        integrated_weight_mass(
            final_prepared
        )
    )

    lambda_scale = (
        final_mass
        / selection_mass
    )

    final_lambda = (
        selected_lambda
        * lambda_scale
    )

    scaling = {
        "selected_lambda":
            selected_lambda,

        "selection_ipcw_mass":
            selection_mass,

        "final_ipcw_mass":
            final_mass,

        "lambda_scale":
            lambda_scale,

        "final_lambda":
            final_lambda,

        "scaling_rule":
            "ipcw-mass",
    }

    (
        seed_root
        / "final_lambda_scaling.json"
    ).write_text(
        json.dumps(
            scaling,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )

    print()
    print(
        "selection_ipcw_mass:",
        selection_mass,
    )

    print(
        "final_ipcw_mass:",
        final_mass,
    )

    print(
        "lambda_scale:",
        f"{lambda_scale:.17g}",
    )

    print(
        "final_lambda:",
        f"{final_lambda:.17g}",
    )

    final_runs = (
        seed_root
        / "final_runs"
    )

    run_models(
        final_prepared,
        final_runs,
        [final_lambda],
        seed_root
        / "final_run.log",
    )

    final_summary = pd.read_csv(
        final_runs
        / "summary.csv"
    )

    if len(final_summary) != 1:
        raise RuntimeError(
            f"Expected one final row; "
            f"found {len(final_summary)}"
        )

    row = final_summary.iloc[0]

    if not bool_value(
        row[
            "global_optimality_certified"
        ]
    ):
        raise RuntimeError(
            "Final solution not globally certified."
        )

    test_violation_rate = float(
        row.get(
            "test_monotonic_violation_rate",
            0.0,
        )
    )

    max_violation = float(
        row.get(
            "test_max_monotonic_violation",
            0.0,
        )
    )

    if (
        abs(test_violation_rate) > 1e-15
        or abs(max_violation) > 1e-15
    ):
        raise RuntimeError(
            "Proposed final model has "
            "a monotonicity violation."
        )

    result = {
        "dataset":
            "Freddie Mac SFLLD sample 2012",

        "schema_version":
            2,

        "seed":
            seed,

        "method":
            "Proposed",

        "endpoint":
            "mortgage termination",

        "n_train_validation":
            39989,

        "n_test":
            9998,

        "selected_validation_lambda":
            selected_lambda,

        "validation_ibs":
            best_validation_ibs,

        "selection_num_splits":
            int(
                selected[
                    "num_splits"
                ]
            ),

        "selection_ipcw_mass":
            selection_mass,

        "final_ipcw_mass":
            final_mass,

        "lambda_scale":
            lambda_scale,

        "final_lambda":
            final_lambda,

        "train_ibs":
            float(
                row[
                    "train_ibs"
                ]
            ),

        "test_ibs":
            float(
                row[
                    "test_ibs"
                ]
            ),

        "num_splits":
            int(
                row[
                    "num_splits"
                ]
            ),

        "global_optimality_certified":
            True,

        "train_monotonic_violation_rate":
            float(
                row.get(
                    "train_monotonic_violation_rate",
                    0.0,
                )
            ),

        "test_monotonic_violation_rate":
            test_violation_rate,

        "test_max_monotonic_violation":
            max_violation,

        "runtime_reportable":
            False,

        "runtime_note":
            (
                "GPU concurrently occupied by "
                "another project during execution."
            ),
    }

    result_path = (
        seed_root
        / f"seed{seed}_final_result.json"
    )

    result_path.write_text(
        json.dumps(
            result,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )

    print()
    print("=" * 120)
    print(
        f"SEED {seed} FINAL RESULT"
    )
    print("=" * 120)

    print(
        json.dumps(
            result,
            indent=2,
            sort_keys=True,
        )
    )

    print()
    print(
        "written:",
        result_path,
    )

    print()
    print(
        f"STATUS: SEED_{seed}_COMPLETE"
    )


if __name__ == "__main__":
    main()

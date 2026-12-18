#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path.cwd()

INPUT_DATA = (
    ROOT
    / "results"
    / "finance_application"
    / "freddie2012_eligible"
    / "freddie2012_eligible.csv.gz"
)

INPUT_PROTOCOL = (
    ROOT
    / "configs"
    / "freddie2012_split_plan.json"
)

TERM = (
    ROOT
    / "results"
    / "finance_application"
    / "freddie2012_termination_audit"
    / "loan_termination_audit.csv.gz"
)

OUT = (
    ROOT
    / "results"
    / "finance_application"
    / "freddie2012_cohort"
)

SPLITS = OUT / "splits"

OUTPUT_DATA = (
    OUT
    / "freddie2012_cohort.csv.gz"
)

OUTPUT_PROTOCOL = (
    ROOT
    / "configs"
    / "freddie2012_protocol.json"
)

CORRECTION = (
    OUT
    / "chronology_correction.json"
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            block = f.read(1024 * 1024)
            if not block:
                break
            h.update(block)

    return h.hexdigest()


def ym_to_index(x):
    if pd.isna(x):
        return np.nan

    try:
        x = int(float(x))
    except Exception:
        return np.nan

    year = x // 100
    month = x % 100

    if year < 1900 or month < 1 or month > 12:
        return np.nan

    return year * 12 + month - 1


print()
print("=" * 120)
print("1. INPUT INTEGRITY")
print("=" * 120)

required = [
    INPUT_DATA,
    INPUT_PROTOCOL,
    TERM,
]

missing = [
    str(p)
    for p in required
    if not p.is_file()
]

if missing:
    print("ERROR — required input files are missing:")
    for p in missing:
        print("  ", p)

    print()
    print("NO FILE WAS MODIFIED.")

else:

    print("Input cohort dataset:", INPUT_DATA)
    print("Input protocol:", INPUT_PROTOCOL)
    print("Termination audit:", TERM)

    print()
    print("Input cohort SHA256:", sha256(INPUT_DATA))
    print("Input protocol SHA256:   ", sha256(INPUT_PROTOCOL))

    source = pd.read_csv(INPUT_DATA)
    term = pd.read_csv(TERM)

    print()
    print("=" * 120)
    print("2. IDENTIFY SOURCE-PRE-ORIGIN TERMINATIONS")
    print("=" * 120)

    first_idx = term["first_payment_date"].map(ym_to_index)
    zb_idx = term["zero_balance_period"].map(ym_to_index)

    mask = (
        first_idx.notna()
        & zb_idx.notna()
        & (zb_idx < first_idx)
    )

    bad = term.loc[
        mask,
        [
            "loan_id",
            "first_payment_date",
            "zero_balance_period",
            "zero_balance_code",
            "last_performance_month",
            "maturity_date",
        ],
    ].copy()

    bad["source_month_difference"] = (
        zb_idx[mask].to_numpy()
        - first_idx[mask].to_numpy()
    ).astype(int)

    bad = bad.sort_values(
        [
            "source_month_difference",
            "loan_id",
        ]
    ).reset_index(drop=True)

    print("Source-pre-origin loans:", len(bad))
    print()
    print(bad.to_string(index=False))

    bad_ids = set(
        bad["loan_id"]
        .astype(str)
        .tolist()
    )

    print()
    print("=" * 120)
    print("3. CROSS-CHECK AGAINST OLD FROZEN DATA")
    print("=" * 120)

    input_ids = source["loan_id"].astype(str)

    affected = source.loc[
        input_ids.isin(bad_ids)
    ].copy()

    print("Affected rows in source frozen dataset:", len(affected))

    cols = [
        c
        for c in [
            "loan_id",
            "time",
            "event",
            "classic_fico",
            "original_cltv",
            "original_upb",
            "original_interest_rate",
            "harp_indicator",
        ]
        if c in affected.columns
    ]

    print()
    print(
        affected[cols]
        .sort_values(["time", "loan_id"])
        .to_string(index=False)
    )

    if len(bad) != 13:
        raise RuntimeError(
            f"Expected exactly 13 source-pre-origin terminations; found {len(bad)}."
        )

    if len(affected) != 13:
        raise RuntimeError(
            f"Expected all 13 anomalous loans in frozen dataset; found {len(affected)}."
        )

    if not np.all(
        pd.to_numeric(
            affected["event"],
            errors="raise",
        ).to_numpy(dtype=int)
        == 1
    ):
        raise RuntimeError(
            "At least one affected row is not an observed termination."
        )

    print()
    print("=" * 120)
    print("4. CONSTRUCT CORRECTED CANONICAL COHORT")
    print("=" * 120)

    corrected = source.loc[
        ~input_ids.isin(bad_ids)
    ].copy()

    corrected = corrected.reset_index(drop=True)

    time = pd.to_numeric(
        corrected["time"],
        errors="raise",
    )

    event = pd.to_numeric(
        corrected["event"],
        errors="raise",
    ).astype(int)

    print("Input rows:", len(source))
    print("Removed:", len(source) - len(corrected))
    print("Corrected N:", len(corrected))

    print()
    print("Corrected events:", int(event.sum()))
    print("Corrected event rate:", f"{event.mean():.8f}")
    print("Minimum observed time:", float(time.min()))
    print("time < 0:", int((time < 0).sum()))
    print("time == 0:", int((time == 0).sum()))
    print("time <= 0:", int((time <= 0).sum()))
    print("missing time:", int(time.isna().sum()))

    if len(corrected) != 49987:
        raise RuntimeError(
            f"Expected corrected N=49,987; found {len(corrected)}."
        )

    if int(event.sum()) != 17267:
        raise RuntimeError(
            f"Expected 17,267 events; found {int(event.sum())}."
        )

    if (time <= 0).any():
        raise RuntimeError(
            "Corrected cohort still contains nonpositive observed times."
        )

    if corrected["loan_id"].astype(str).duplicated().any():
        raise RuntimeError(
            "Duplicate loan IDs detected after correction."
        )

    print()
    print("=" * 120)
    print("5. WRITE FINAL CANONICAL DATA")
    print("=" * 120)

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    SPLITS.mkdir(
        parents=True,
        exist_ok=True,
    )

    if OUTPUT_DATA.exists() or OUTPUT_PROTOCOL.exists():
        print(
            "WARNING: final artifacts already exist."
        )
        print(
            "They will NOT be silently replaced by this script."
        )
        print()
        print("Existing data:", OUTPUT_DATA.exists())
        print("Existing freeze:", OUTPUT_PROTOCOL.exists())

        write_allowed = False

    else:
        write_allowed = True

    if write_allowed:

        corrected.to_csv(
            OUTPUT_DATA,
            index=False,
            compression="gzip",
        )

        print("Written:", OUTPUT_DATA)
        print("final canonical SHA256:", sha256(OUTPUT_DATA))

        print()
        print("=" * 120)
        print("6. CREATE FIVE FIXED EVENT-STRATIFIED 60/20/20 SPLITS")
        print("=" * 120)

        split_rows = []
        split_manifests = {}

        for seed in [1, 2, 3, 4, 5]:

            train, holdout = train_test_split(
                corrected,
                test_size=0.40,
                random_state=seed,
                stratify=corrected["event"],
            )

            validation, test = train_test_split(
                holdout,
                test_size=0.50,
                random_state=seed,
                stratify=holdout["event"],
            )

            train = train.reset_index(drop=True)
            validation = validation.reset_index(drop=True)
            test = test.reset_index(drop=True)

            seed_dir = SPLITS / f"seed{seed}"
            seed_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            paths = {
                "train": seed_dir / "train_raw.csv.gz",
                "validation": seed_dir / "validation_raw.csv.gz",
                "test": seed_dir / "test_raw.csv.gz",
            }

            parts = {
                "train": train,
                "validation": validation,
                "test": test,
            }

            ids = {
                name: set(
                    frame["loan_id"]
                    .astype(str)
                    .tolist()
                )
                for name, frame in parts.items()
            }

            if ids["train"] & ids["validation"]:
                raise RuntimeError(
                    f"Seed {seed}: train/validation overlap."
                )

            if ids["train"] & ids["test"]:
                raise RuntimeError(
                    f"Seed {seed}: train/test overlap."
                )

            if ids["validation"] & ids["test"]:
                raise RuntimeError(
                    f"Seed {seed}: validation/test overlap."
                )

            union = (
                ids["train"]
                | ids["validation"]
                | ids["test"]
            )

            if len(union) != len(corrected):
                raise RuntimeError(
                    f"Seed {seed}: split union does not equal corrected cohort."
                )

            manifest_parts = {}

            for name in [
                "train",
                "validation",
                "test",
            ]:
                frame = parts[name]

                frame.to_csv(
                    paths[name],
                    index=False,
                    compression="gzip",
                )

                n = len(frame)
                events = int(
                    pd.to_numeric(
                        frame["event"],
                        errors="raise",
                    ).sum()
                )

                rate = events / n

                split_rows.append(
                    {
                        "seed": seed,
                        "split": name,
                        "n": n,
                        "events": events,
                        "event_rate": rate,
                        "min_time": float(
                            pd.to_numeric(
                                frame["time"],
                                errors="raise",
                            ).min()
                        ),
                        "nonpositive_time": int(
                            (
                                pd.to_numeric(
                                    frame["time"],
                                    errors="raise",
                                )
                                <= 0
                            ).sum()
                        ),
                    }
                )

                manifest_parts[name] = {
                    "n": n,
                    "events": events,
                    "event_rate": rate,
                    "sha256": sha256(
                        paths[name]
                    ),
                }

            manifest = {
                "dataset": (
                    "Freddie Mac SFLLD sample 2012 "
                    "chronology-corrected"
                ),
                "seed": seed,
                "stratification": (
                    "60-month termination indicator"
                ),
                "split_procedure": (
                    "60/40 stratified split followed by "
                    "50/50 stratified split of holdout"
                ),
                "parts": manifest_parts,
            }

            split_manifests[str(seed)] = manifest

            with open(
                seed_dir / "split_manifest.json",
                "w",
            ) as f:
                json.dump(
                    manifest,
                    f,
                    indent=2,
                    sort_keys=True,
                )

        split_summary = pd.DataFrame(
            split_rows
        )

        split_summary.to_csv(
            OUT / "split_summary.csv",
            index=False,
        )

        print(
            split_summary.to_string(
                index=False,
                formatters={
                    "event_rate": (
                        lambda x: f"{x:.6f}"
                    )
                },
            )
        )

        if (
            split_summary[
                "nonpositive_time"
            ].sum()
            != 0
        ):
            raise RuntimeError(
                "At least one final split contains nonpositive time."
            )

        print()
        print("=" * 120)
        print("7. WRITE CHRONOLOGY CORRECTION RECORD")
        print("=" * 120)

        correction_record = {
            "correction_version": 2,
            "reason": (
                "Exclude mortgages whose observed "
                "zero-balance termination precedes "
                "the first-payment date."
            ),
            "time_origin": (
                "first-payment month"
            ),
            "source_rule": (
                "zero_balance_period < first_payment_date"
            ),
            "removed_n": len(bad),
            "removed_loan_ids": sorted(
                bad_ids
            ),
            "input_n": len(source),
            "output_n": len(corrected),
            "input_events": int(
                pd.to_numeric(
                    source["event"],
                    errors="raise",
                ).sum()
            ),
            "output_events": int(event.sum()),
            "input_canonical_path": str(
                INPUT_DATA.relative_to(ROOT)
            ),
            "input_canonical_sha256": sha256(
                INPUT_DATA
            ),
            "output_canonical_path": str(
                OUTPUT_DATA.relative_to(ROOT)
            ),
            "output_canonical_sha256": sha256(
                OUTPUT_DATA
            ),
            "input_protocol_path": str(
                INPUT_PROTOCOL.relative_to(ROOT)
            ),
            "input_protocol_sha256": sha256(
                INPUT_PROTOCOL
            ),
            "scientific_interpretation": (
                "These loans experienced the endpoint "
                "before entering the risk set defined "
                "by the application's time origin. "
                "No observed event time was clipped, "
                "shifted, or otherwise modified."
            ),
            "same_month_terminations": (
                "Retained. A zero-balance period equal "
                "to the first-payment month occurs "
                "during the first month of follow-up "
                "under the existing month-index convention."
            ),
            "model_results_used_for_correction": False,
            "gpu_used": False,
        }

        with open(
            CORRECTION,
            "w",
        ) as f:
            json.dump(
                correction_record,
                f,
                indent=2,
                sort_keys=True,
            )

        print(json.dumps(
            correction_record,
            indent=2,
            sort_keys=True,
        ))

        print()
        print("=" * 120)
        print("8. CREATE COHORT PROTOCOL")
        print("=" * 120)

        with open(INPUT_PROTOCOL) as f:
            freeze = json.load(f)

        cohort_protocol = freeze.copy()

        cohort_protocol[
            "schema_version"
        ] = 2

        cohort_protocol[
            "protocol_status"
        ] = (
            "FROZEN_BEFORE_FINAL_MODEL_FITTING"
        )

        cohort_protocol[
            "chronology_correction"
        ] = {
            "status": "APPLIED_BEFORE_FINAL_ANALYSIS",
            "rule": (
                "exclude source zero-balance "
                "termination before first-payment date"
            ),
            "removed_n": 13,
            "input_n": 50000,
            "output_n": 49987,
            "input_events": 17280,
            "output_events": 17267,
            "correction_record": str(
                CORRECTION.relative_to(ROOT)
            ),
            "no_time_clipping": True,
            "no_outcome_based_feature_change": True,
        }

        if "dataset" in cohort_protocol:
            cohort_protocol["dataset"] = dict(
                cohort_protocol["dataset"]
            )

            cohort_protocol["dataset"][
                "n_loans"
            ] = 49987

            cohort_protocol["dataset"][
                "canonical_dataset"
            ] = str(
                OUTPUT_DATA.relative_to(ROOT)
            )

            cohort_protocol["dataset"][
                "canonical_dataset_sha256"
            ] = sha256(OUTPUT_DATA)

        if "splitting" in cohort_protocol:
            cohort_protocol["splitting"] = dict(
                cohort_protocol["splitting"]
            )

            cohort_protocol["splitting"][
                "split_note"
            ] = (
                "Fractions remain 60/20/20; "
                "integer split sizes differ by at most "
                "one observation because N=49,987."
            )

        cohort_protocol[
            "split_plan"
        ] = {
            "path": str(
                INPUT_PROTOCOL.relative_to(ROOT)
            ),
            "sha256": sha256(
                INPUT_PROTOCOL
            ),
        }

        cohort_protocol[
            "split_manifests"
        ] = split_manifests

        with open(
            OUTPUT_PROTOCOL,
            "w",
        ) as f:
            json.dump(
                cohort_protocol,
                f,
                indent=2,
                sort_keys=True,
            )

        print("Cohort protocol:", OUTPUT_PROTOCOL)
        print("Cohort protocol SHA256:", sha256(OUTPUT_PROTOCOL))

        print()
        print("=" * 120)
        print("9. FINAL INTEGRITY CHECK")
        print("=" * 120)

        check = pd.read_csv(
            OUTPUT_DATA
        )

        check_time = pd.to_numeric(
            check["time"],
            errors="raise",
        )

        check_event = pd.to_numeric(
            check["event"],
            errors="raise",
        ).astype(int)

        print("N:", len(check))
        print("Events:", int(check_event.sum()))
        print(
            "Event rate:",
            f"{check_event.mean():.8f}",
        )
        print(
            "Minimum time:",
            float(check_time.min()),
        )
        print(
            "Nonpositive times:",
            int((check_time <= 0).sum()),
        )
        print(
            "Removed IDs still present:",
            int(
                check["loan_id"]
                .astype(str)
                .isin(bad_ids)
                .sum()
            ),
        )

        print()
        print("Final cohort:")
        print(OUTPUT_DATA)
        print()
        print("Final cohort SHA256:")
        print(sha256(OUTPUT_DATA))
        print()
        print("Cohort protocol:")
        print(OUTPUT_PROTOCOL)
        print()
        print("Cohort protocol SHA256:")
        print(sha256(OUTPUT_PROTOCOL))

        print()
        print("=" * 120)
        print("STATUS: CHRONOLOGY_CORRECTED_FROZEN")
        print("=" * 120)

        print()

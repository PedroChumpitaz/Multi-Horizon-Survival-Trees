#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path.cwd()

SRC = (
    ROOT
    / "results"
    / "finance_application"
    / "freddie2012_extracted"
    / "freddie2012_termination_raw_extracted.csv.gz"
)

OUT = (
    ROOT
    / "results"
    / "finance_application"
    / "freddie2012_eligible"
)

SPLIT_ROOT = OUT / "splits"

CONFIG = (
    ROOT
    / "configs"
    / "freddie2012_split_plan.json"
)

OUT.mkdir(parents=True, exist_ok=True)
SPLIT_ROOT.mkdir(parents=True, exist_ok=True)



FEATURES = [
    "classic_fico",
    "mi_percentage",
    "original_cltv",
    "original_upb",
    "original_interest_rate",
    "original_loan_term",
    "num_borrowers",
    "occupancy_status",
    "channel",
    "property_type",
    "loan_purpose",
    "harp_indicator",
]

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

assert set(NUMERIC + CATEGORICAL) == set(FEATURES)


EXCLUDED = {
    "original_dti":
        (
            "Excluded before model fitting because 34.8% is structurally "
            "unavailable in the 2012 sample; Freddie Mac states that all "
            "HARP loans disclose DTI as Not Available. HARP status is "
            "retained explicitly."
        ),

    "original_ltv":
        (
            "Excluded before model fitting because it is highly redundant "
            "with original CLTV in the audited sample (correlation 0.9605). "
            "CLTV is retained."
        ),

    "property_state":
        (
            "Excluded before model fitting to avoid a 53-level geographic "
            "segmentation in the primary interpretable application."
        ),

    "num_units":
        (
            "Excluded before model fitting because the audited sample is "
            "overwhelmingly one-unit mortgages."
        ),

    "first_time_homebuyer":
        (
            "Excluded before model fitting because only 4.83% of the "
            "sample is in the positive category."
        ),

    "super_conforming_flag":
        (
            "Excluded before model fitting because only 2.90% of the "
            "sample is in the positive category."
        ),

    "prepayment_penalty":
        "Excluded because it is constant in the audited sample.",

    "amortization_type":
        "Excluded because it is constant in the audited sample.",
}


HORIZONS = [
    6,
    12,
    24,
    36,
    48,
    60,
]

SEEDS = [
    1,
    2,
    3,
    4,
    5,
]


TRAIN_FRACTION = 0.60
VALIDATION_FRACTION = 0.20
TEST_FRACTION = 0.20

MAX_DEPTH = 2

MIN_LEAF = 1000

LAMBDA_GRID = [
    0.0,
    1.0,
    2.0,
    5.0,
    10.0,
    20.0,
    40.0,
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()



print()
print("=" * 120)
print("1. LOAD EXTRACTED DATA")
print("=" * 120)

x = pd.read_csv(
    SRC,
    dtype={
        "loan_id": str,
    },
)


required = (
    ["loan_id", "time", "event"]
    + FEATURES
)

missing = [
    c
    for c in required
    if c not in x.columns
]

if missing:
    raise RuntimeError(
        f"Missing required columns: {missing}"
    )


x = x[
    required
].copy()


if len(x) != 50000:
    raise RuntimeError(
        f"Expected 50,000 rows, found {len(x)}"
    )

if x["loan_id"].nunique() != 50000:
    raise RuntimeError(
        "loan_id is not unique."
    )


x["time"] = pd.to_numeric(
    x["time"],
    errors="raise",
)

x["event"] = pd.to_numeric(
    x["event"],
    errors="raise",
).astype(int)


if set(
    x["event"].unique()
) - {0, 1}:
    raise RuntimeError(
        "event must be binary."
    )



x.loc[
    x["event"] == 0,
    "time",
] = 60.5


if (
    x.loc[
        x["event"] == 1,
        "time",
    ]
    > 60
).any():
    raise RuntimeError(
        "Event after month 60 found in frozen endpoint."
    )


print(
    "Rows:",
    f"{len(x):,}",
)

print(
    "Events:",
    f"{int(x['event'].sum()):,}",
)

print(
    "Event rate:",
    f"{100*x['event'].mean():.2f}%",
)

print(
    "Administrative censoring time:",
    "60.5 months",
)



print()
print("=" * 120)
print("2. FROZEN FEATURE AUDIT")
print("=" * 120)


for col in NUMERIC:

    x[col] = pd.to_numeric(
        x[col],
        errors="coerce",
    )


feature_rows = []


for col in FEATURES:

    missing_n = int(
        x[col].isna().sum()
    )

    unique = int(
        x[col].nunique(
            dropna=True
        )
    )

    feature_rows.append({
        "feature":
            col,

        "type":
            (
                "numeric"
                if col in NUMERIC
                else "categorical"
            ),

        "missing":
            missing_n,

        "missing_rate":
            missing_n
            / len(x),

        "unique_nonmissing":
            unique,
    })


feature_audit = pd.DataFrame(
    feature_rows
)

feature_audit.to_csv(
    OUT
    / "frozen_feature_audit.csv",
    index=False,
)


print(
    feature_audit.to_string(
        index=False,
        formatters={
            "missing_rate":
                lambda z:
                    f"{100*z:7.4f}%"
        },
    )
)


max_missing = float(
    feature_audit[
        "missing_rate"
    ].max()
)

if max_missing > 0.005:
    raise RuntimeError(
        "Frozen feature has >0.5% missingness."
    )



canonical = (
    OUT
    / "freddie2012_eligible.csv.gz"
)

x.to_csv(
    canonical,
    index=False,
    compression="gzip",
)



print()
print("=" * 120)
print("3. CREATE FIVE FIXED 60/20/20 SPLITS")
print("=" * 120)


split_summary_rows = []


for seed in SEEDS:

    indices = np.arange(
        len(x)
    )

    train_idx, temp_idx = train_test_split(
        indices,
        test_size=0.40,
        random_state=seed,
        stratify=x["event"].to_numpy(),
    )


    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        random_state=seed,
        stratify=x.iloc[
            temp_idx
        ]["event"].to_numpy(),
    )


    parts = {
        "train":
            np.sort(train_idx),

        "validation":
            np.sort(val_idx),

        "test":
            np.sort(test_idx),
    }


    split_dir = (
        SPLIT_ROOT
        / f"seed{seed}"
    )

    split_dir.mkdir(
        parents=True,
        exist_ok=True,
    )


    manifest = {
        "dataset":
            "Freddie Mac SFLLD sample 2012",

        "seed":
            seed,

        "stratification":
            "event_by_60_months",

        "train_fraction":
            TRAIN_FRACTION,

        "validation_fraction":
            VALIDATION_FRACTION,

        "test_fraction":
            TEST_FRACTION,

        "parts":
            {},
    }


    seen = set()


    for name, idx in parts.items():

        frame = x.iloc[
            idx
        ].copy()


        ids = set(
            frame[
                "loan_id"
            ].astype(str)
        )


        if seen.intersection(
            ids
        ):
            raise RuntimeError(
                f"Split overlap in seed {seed}"
            )

        seen.update(
            ids
        )


        frame.to_csv(
            split_dir
            / f"{name}_raw.csv.gz",
            index=False,
            compression="gzip",
        )


        pd.DataFrame({
            "loan_id":
                frame[
                    "loan_id"
                ].astype(str)
        }).to_csv(
            split_dir
            / f"{name}_loan_ids.csv",
            index=False,
        )


        manifest[
            "parts"
        ][name] = {
            "n":
                int(
                    len(frame)
                ),

            "events":
                int(
                    frame[
                        "event"
                    ].sum()
                ),

            "event_rate":
                float(
                    frame[
                        "event"
                    ].mean()
                ),
        }


        split_summary_rows.append({
            "seed":
                seed,

            "split":
                name,

            "n":
                len(frame),

            "events":
                int(
                    frame[
                        "event"
                    ].sum()
                ),

            "event_rate":
                float(
                    frame[
                        "event"
                    ].mean()
                ),
        })


    if len(seen) != 50000:
        raise RuntimeError(
            f"Seed {seed} does not cover all loans."
        )


    with (
        split_dir
        / "split_manifest.json"
    ).open(
        "w"
    ) as handle:

        json.dump(
            manifest,
            handle,
            indent=2,
        )


split_summary = pd.DataFrame(
    split_summary_rows
)

split_summary.to_csv(
    OUT
    / "split_summary.csv",
    index=False,
)


print(
    split_summary.to_string(
        index=False,
        formatters={
            "event_rate":
                lambda z:
                    f"{100*z:6.2f}%"
        },
    )
)



print()
print("=" * 120)
print("4. EVENT COUNTS BY BUSINESS HORIZON")
print("=" * 120)


horizon_rows = []


for h in HORIZONS:

    e = (
        (x["event"] == 1)
        &
        (
            x["time"]
            <= h
        )
    )


    horizon_rows.append({
        "horizon_months":
            h,

        "events":
            int(
                e.sum()
            ),

        "event_rate":
            float(
                e.mean()
            ),
    })


horizon = pd.DataFrame(
    horizon_rows
)

horizon.to_csv(
    OUT
    / "frozen_event_rate_by_horizon.csv",
    index=False,
)


print(
    horizon.to_string(
        index=False,
        formatters={
            "event_rate":
                lambda z:
                    f"{100*z:6.2f}%"
        },
    )
)



freeze = {
    "schema_version":
        1,

    "protocol_status":
        "FROZEN_BEFORE_MODEL_FITTING",

    "application_name":
        "Multi-horizon mortgage termination prediction",

    "dataset":
        {
            "source":
                "Freddie Mac Single-Family Loan-Level Dataset",

            "sample":
                "Standard Dataset sample, 2012 vintage",

            "n_loans":
                50000,

            "unit":
                "mortgage",

            "predictor_time":
                "origination",

            "source_extracted_sha256":
                sha256(
                    SRC
                ),

            "canonical_dataset":
                str(
                    canonical.relative_to(
                        ROOT
                    )
                ),

            "canonical_dataset_sha256":
                sha256(
                    canonical
                ),
        },

    "endpoint":
        {
            "name":
                "mortgage termination",

            "definition":
                (
                    "first Freddie Mac zero-balance termination "
                    "within 60 months after first payment"
                ),

            "event":
                "any zero-balance code",

            "administrative_censoring_month":
                60.5,

            "maximum_prediction_horizon_months":
                60,

            "important_interpretation":
                (
                    "The endpoint is mortgage termination, not default. "
                    "In the audited 2012 sample, 98.0% of terminations "
                    "within 60 months are code 01 voluntary payoff."
                ),

            "unexpected_early_censoring":
                0,
        },

    "prediction_horizons_months":
        HORIZONS,

    "features":
        {
            "frozen":
                FEATURES,

            "numeric":
                NUMERIC,

            "categorical":
                CATEGORICAL,

            "excluded_before_fitting":
                EXCLUDED,
        },

    "preprocessing":
        {
            "numeric":
                (
                    "raw scale for tree models; any missing numeric "
                    "values imputed using the training-sample median "
                    "within each split"
                ),

            "categorical":
                (
                    "one-hot encoding fit on the training sample "
                    "within each split; unseen validation/test levels "
                    "mapped to the reference/all-zero representation"
                ),

            "outcome_in_preprocessing":
                False,

            "test_information_in_preprocessing":
                False,

            "standardization":
                (
                    "none for tree models; method-specific scaling "
                    "may be used by Cox using training data only"
                ),
        },

    "splitting":
        {
            "seeds":
                SEEDS,

            "train_fraction":
                TRAIN_FRACTION,

            "validation_fraction":
                VALIDATION_FRACTION,

            "test_fraction":
                TEST_FRACTION,

            "stratification":
                "60-month event indicator",

            "test_used_once_after_selection":
                True,
        },

    "proposed_method":
        {
            "maximum_depth":
                MAX_DEPTH,

            "minimum_leaf_size":
                MIN_LEAF,

            "lambda_grid":
                LAMBDA_GRID,

            "lambda_selection":
                "validation IBS",

            "selection_tolerance":
                1e-12,

            "final_lambda_scaling":
                "ipcw-mass",

            "time_weights":
                "trapezoid",

            "monotonicity":
                "nonincreasing survival probabilities across horizons",
        },

    "evaluation":
        {
            "primary_metric":
                "held-out integrated Brier score",

            "reported_summary":
                "mean and standard error across five fixed splits",

            "common_horizons":
                HORIZONS,

            "common_test_metric_across_methods":
                True,
        },

    "baselines":
        [
            "Cox proportional hazards",
            "Random Survival Forest",
            "SurTree",
            "Optimal Sparse Survival Trees",
        ],

    "notes":
        [
            (
                "No model result was inspected when defining the frozen "
                "feature set or endpoint."
            ),
            (
                "DTI was excluded because its missingness is structural "
                "for HARP loans, not because of predictive performance."
            ),
            (
                "Original LTV was excluded because original CLTV was "
                "retained as the prespecified leverage measure."
            ),
        ],
}


with CONFIG.open(
    "w"
) as handle:

    json.dump(
        freeze,
        handle,
        indent=2,
    )



txt = OUT / "FINANCE_APPLICATION_FREEZE.txt"

with txt.open(
    "w"
) as handle:

    handle.write(
        "TMLR FINANCIAL APPLICATION FREEZE\n"
    )

    handle.write(
        "=================================\n\n"
    )

    handle.write(
        "Application: Multi-horizon mortgage termination prediction\n"
    )

    handle.write(
        "Dataset: Freddie Mac SFLLD Standard sample, 2012 vintage\n"
    )

    handle.write(
        "N: 50,000 mortgages\n"
    )

    handle.write(
        "Endpoint: first zero-balance termination within 60 months\n"
    )

    handle.write(
        "Interpretation: termination, NOT default\n"
    )

    handle.write(
        "98.0% of 60-month terminations are voluntary payoff (ZBC 01)\n"
    )

    handle.write(
        "Horizons: 6, 12, 24, 36, 48, 60 months\n"
    )

    handle.write(
        "Splits: five fixed event-stratified 60/20/20 splits\n"
    )

    handle.write(
        "Depth: 2\n"
    )

    handle.write(
        "Minimum leaf: 1,000\n"
    )

    handle.write(
        "Lambda grid: 0, 1, 2, 5, 10, 20, 40\n\n"
    )

    handle.write(
        "Frozen predictors:\n"
    )

    for feature in FEATURES:
        handle.write(
            f"  - {feature}\n"
        )


print()
print("=" * 120)
print("5. FREEZE")
print("=" * 120)

print(
    "Freeze JSON:",
    CONFIG.relative_to(
        ROOT
    ),
)

print(
    "Canonical data:",
    canonical.relative_to(
        ROOT
    ),
)

print(
    "Canonical SHA256:",
    sha256(
        canonical
    ),
)

print()
print(
    "STATUS: FROZEN_BEFORE_MODEL_FITTING"
)

#!/usr/bin/env python3

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path.cwd()

ORIG = (
    ROOT
    / "sample_2012"
    / "sample_orig_2012.txt"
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
    / "freddie2012_extracted"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


ORIG_COLS = [
    "classic_fico",
    "first_payment_date",
    "first_time_homebuyer",
    "maturity_date",
    "msa",
    "mi_percentage",
    "num_units",
    "occupancy_status",
    "original_cltv",
    "original_dti",
    "original_upb",
    "original_ltv",
    "original_interest_rate",
    "channel",
    "prepayment_penalty",
    "amortization_type",
    "property_state",
    "property_type",
    "postal_code",
    "loan_id",
    "loan_purpose",
    "original_loan_term",
    "num_borrowers",
    "seller_name",
    "super_conforming_flag",
    "pre_harp_loan_sequence",
    "special_eligibility_program",
    "harp_indicator",
    "property_valuation_method",
    "interest_only_indicator",
    "vantagescore_4",
]



CANDIDATES = [
    "classic_fico",
    "first_time_homebuyer",
    "mi_percentage",
    "num_units",
    "occupancy_status",
    "original_cltv",
    "original_dti",
    "original_upb",
    "original_ltv",
    "original_interest_rate",
    "channel",
    "property_state",
    "property_type",
    "loan_purpose",
    "original_loan_term",
    "num_borrowers",
    "super_conforming_flag",
    "harp_indicator",
]


NUMERIC = [
    "classic_fico",
    "mi_percentage",
    "num_units",
    "original_cltv",
    "original_dti",
    "original_upb",
    "original_ltv",
    "original_interest_rate",
    "original_loan_term",
    "num_borrowers",
]


CATEGORICAL = [
    x
    for x in CANDIDATES
    if x not in NUMERIC
]


SENTINELS = {
    "classic_fico":
        {"9999"},

    "first_time_homebuyer":
        {"9"},

    "mi_percentage":
        {"999"},

    "num_units":
        {"99"},

    "occupancy_status":
        {"9"},

    "original_cltv":
        {"999"},

    "original_dti":
        {"999"},

    "original_ltv":
        {"999"},

    "channel":
        {"9"},

    "property_type":
        {"99"},

    "loan_purpose":
        {"9"},

    "num_borrowers":
        {"99"},
}


def clean(x):
    if x is None:
        return ""

    return str(x).strip()



print()
print("=" * 120)
print("1. LOAD ORIGINATION DATA")
print("=" * 120)


rows = []


with ORIG.open(
    "r",
    encoding="utf-8",
    errors="replace",
) as handle:

    reader = csv.reader(
        handle,
        delimiter="|",
    )

    for row in reader:

        if len(row) != 31:
            raise RuntimeError(
                f"Unexpected origination width: {len(row)}"
            )

        rec = dict(
            zip(
                ORIG_COLS,
                row,
            )
        )

        rows.append(
            rec
        )


orig = pd.DataFrame(
    rows
)


print(
    "Origination rows:",
    f"{len(orig):,}",
)

print(
    "Unique loan IDs:",
    f"{orig['loan_id'].nunique():,}",
)


if len(orig) != 50000:
    raise RuntimeError(
        f"Expected 50,000 loans, found {len(orig)}"
    )

if orig["loan_id"].nunique() != 50000:
    raise RuntimeError(
        "Loan IDs are not unique."
    )



for col in CANDIDATES:

    orig[col] = (
        orig[col]
        .map(clean)
    )

    sentinels = SENTINELS.get(
        col,
        set(),
    )

    if sentinels:

        orig.loc[
            orig[col].isin(
                sentinels
            ),
            col,
        ] = np.nan

    orig.loc[
        orig[col] == "",
        col,
    ] = np.nan


for col in NUMERIC:

    orig[col] = pd.to_numeric(
        orig[col],
        errors="coerce",
    )



print()
print("=" * 120)
print("2. DEFINE 60-MONTH TERMINATION ENDPOINT")
print("=" * 120)


term = pd.read_csv(
    TERM,
    dtype={
        "loan_id":
            str,

        "zero_balance_code":
            str,
    },
)


if len(term) != 50000:
    raise RuntimeError(
        f"Expected 50,000 termination rows, found {len(term)}"
    )


term["zero_balance_month"] = pd.to_numeric(
    term["zero_balance_month"],
    errors="coerce",
)

term["last_performance_month"] = pd.to_numeric(
    term["last_performance_month"],
    errors="coerce",
)


term["event"] = (
    term["zero_balance_month"].notna()
    &
    (
        term["zero_balance_month"]
        <= 60
    )
).astype(int)


term["time"] = np.where(
    term["event"] == 1,
    term["zero_balance_month"],
    60.0,
)


bad_censor = (
    (term["event"] == 0)
    &
    (
        term["last_performance_month"].isna()
        |
        (
            term["last_performance_month"]
            < 60
        )
    )
)


print(
    "Events by 60 months:",
    f"{int(term['event'].sum()):,}",
)

print(
    "Censored administratively at 60 months:",
    f"{int((term['event'] == 0).sum()):,}",
)

print(
    "Unexpected early censoring:",
    f"{int(bad_censor.sum()):,}",
)


if bad_censor.sum() != 0:
    raise RuntimeError(
        "Unexpected early censoring detected."
    )



keep_term = [
    "loan_id",
    "time",
    "event",
    "zero_balance_code",
    "zero_balance_month",
]


data = orig[
    [
        "loan_id"
    ]
    +
    CANDIDATES
].merge(
    term[
        keep_term
    ],
    on="loan_id",
    how="inner",
    validate="one_to_one",
)


if len(data) != 50000:
    raise RuntimeError(
        f"Merged dataset has {len(data)} rows."
    )



print()
print("=" * 120)
print("3. FEATURE AUDIT")
print("=" * 120)


audit_rows = []


for col in CANDIDATES:

    x = data[
        col
    ]

    missing = int(
        x.isna().sum()
    )

    unique = int(
        x.nunique(
            dropna=True
        )
    )


    if col in NUMERIC:

        valid = pd.to_numeric(
            x,
            errors="coerce",
        ).dropna()

        audit_rows.append({
            "feature":
                col,

            "type":
                "numeric",

            "n":
                len(x),

            "missing":
                missing,

            "missing_rate":
                missing
                / len(x),

            "unique_nonmissing":
                unique,

            "min":
                valid.min()
                if len(valid)
                else np.nan,

            "q05":
                valid.quantile(0.05)
                if len(valid)
                else np.nan,

            "q25":
                valid.quantile(0.25)
                if len(valid)
                else np.nan,

            "median":
                valid.quantile(0.50)
                if len(valid)
                else np.nan,

            "q75":
                valid.quantile(0.75)
                if len(valid)
                else np.nan,

            "q95":
                valid.quantile(0.95)
                if len(valid)
                else np.nan,

            "max":
                valid.max()
                if len(valid)
                else np.nan,
        })


    else:

        audit_rows.append({
            "feature":
                col,

            "type":
                "categorical",

            "n":
                len(x),

            "missing":
                missing,

            "missing_rate":
                missing
                / len(x),

            "unique_nonmissing":
                unique,

            "min":
                np.nan,

            "q05":
                np.nan,

            "q25":
                np.nan,

            "median":
                np.nan,

            "q75":
                np.nan,

            "q95":
                np.nan,

            "max":
                np.nan,
        })


audit = pd.DataFrame(
    audit_rows
)


audit.to_csv(
    OUT
    / "feature_audit.csv",
    index=False,
)


print(
    audit[
        [
            "feature",
            "type",
            "missing_rate",
            "unique_nonmissing",
        ]
    ].to_string(
        index=False,
        formatters={
            "missing_rate":
                lambda x:
                    f"{100*x:6.2f}%"
        },
    )
)



category_rows = []


for col in CATEGORICAL:

    counts = (
        data[col]
        .fillna(
            "<MISSING>"
        )
        .value_counts(
            dropna=False
        )
    )


    for value, n in counts.items():

        category_rows.append({
            "feature":
                col,

            "value":
                value,

            "n":
                int(n),

            "fraction":
                n
                / len(data),
        })


category_df = pd.DataFrame(
    category_rows
)


category_df.to_csv(
    OUT
    / "categorical_levels.csv",
    index=False,
)


print()
print("=" * 120)
print("4. CATEGORICAL LEVELS")
print("=" * 120)


for col in CATEGORICAL:

    print()
    print(f"[{col}]")

    x = category_df[
        category_df["feature"]
        == col
    ]

    print(
        x.head(25).to_string(
            index=False,
            formatters={
                "fraction":
                    lambda y:
                        f"{100*y:6.2f}%"
            },
        )
    )



print()
print("=" * 120)
print("5. TERMINATION EVENT RATE BY HORIZON")
print("=" * 120)


horizons = [
    6,
    12,
    24,
    36,
    48,
    60,
]


hrows = []


for h in horizons:

    event_h = (
        term["zero_balance_month"].notna()
        &
        (
            term["zero_balance_month"]
            <= h
        )
    )


    hrows.append({
        "horizon_months":
            h,

        "events":
            int(
                event_h.sum()
            ),

        "event_rate":
            float(
                event_h.mean()
            ),
    })


horizon = pd.DataFrame(
    hrows
)


horizon.to_csv(
    OUT
    / "event_rate_by_horizon.csv",
    index=False,
)


print(
    horizon.to_string(
        index=False,
        formatters={
            "event_rate":
                lambda x:
                    f"{100*x:6.2f}%"
        },
    )
)



print()
print("=" * 120)
print("6. NUMERIC FEATURE SUMMARY BY 60-MONTH EVENT")
print("=" * 120)


numeric_event_rows = []


for col in NUMERIC:

    for event_value in [
        0,
        1,
    ]:

        x = pd.to_numeric(
            data.loc[
                data["event"]
                == event_value,
                col,
            ],
            errors="coerce",
        ).dropna()


        numeric_event_rows.append({
            "feature":
                col,

            "event":
                event_value,

            "n_nonmissing":
                len(x),

            "mean":
                x.mean()
                if len(x)
                else np.nan,

            "median":
                x.median()
                if len(x)
                else np.nan,

            "std":
                x.std(ddof=1)
                if len(x) > 1
                else np.nan,
        })


numeric_event = pd.DataFrame(
    numeric_event_rows
)


numeric_event.to_csv(
    OUT
    / "numeric_by_event.csv",
    index=False,
)


print(
    numeric_event.to_string(
        index=False
    )
)



print()
print("=" * 120)
print("7. NUMERIC CORRELATION AUDIT")
print("=" * 120)


corr = (
    data[
        NUMERIC
    ]
    .apply(
        pd.to_numeric,
        errors="coerce",
    )
    .corr()
)


corr.to_csv(
    OUT
    / "numeric_correlations.csv",
)


pairs = []


for i, a in enumerate(
    NUMERIC
):

    for b in NUMERIC[
        i + 1:
    ]:

        value = corr.loc[
            a,
            b,
        ]

        if pd.notna(
            value
        ):

            pairs.append(
                (
                    abs(
                        float(
                            value
                        )
                    ),
                    float(
                        value
                    ),
                    a,
                    b,
                )
            )


pairs.sort(
    reverse=True
)


for abs_value, value, a, b in pairs[:20]:

    print(
        f"{a:28s} "
        f"{b:28s} "
        f"corr={value: .4f}"
    )



raw_path = (
    OUT
    / "freddie2012_termination_raw_extracted.csv.gz"
)


data.to_csv(
    raw_path,
    index=False,
    compression="gzip",
)


summary = {
    "dataset":
        "Freddie Mac SFLLD sample 2012",

    "status":
        "EXTRACTED_ONLY",

    "endpoint":
        "time to any zero-balance termination within 60 months",

    "n":
        int(
            len(data)
        ),

    "events_60m":
        int(
            data["event"].sum()
        ),

    "censored_60m":
        int(
            (
                data["event"]
                == 0
            ).sum()
        ),

    "candidate_horizons_months":
        horizons,

    "candidate_features":
        CANDIDATES,

    "numeric_candidates":
        NUMERIC,

    "categorical_candidates":
        CATEGORICAL,

    "important_note":
        (
            "No predictor was selected using outcome performance; "
            "feature freeze remains pending."
        ),
}


with (
    OUT
    / "extracted_summary.json"
).open(
    "w"
) as handle:

    json.dump(
        summary,
        handle,
        indent=2,
    )


print()
print("=" * 120)
print("8. EXTRACTED STATUS")
print("=" * 120)

print(
    f"Rows:             {len(data):,}"
)

print(
    f"Events at 60m:    {int(data['event'].sum()):,}"
)

print(
    f"Censored at 60m:  {int((data['event'] == 0).sum()):,}"
)

print(
    f"Candidate features: {len(CANDIDATES)}"
)

print()
print(
    "No imputation was performed."
)

print(
    "No feature was selected using predictive results."
)

print(
    "No train/validation/test split was generated."
)

print(
    "No model was fitted."
)


print()
print("=" * 120)
print("FILES WRITTEN")
print("=" * 120)

for path in sorted(
    OUT.iterdir()
):

    print(
        path.relative_to(
            ROOT
        )
    )


print()
print("=" * 120)
print("EXTRACTED BUILD COMPLETE")
print("=" * 120)

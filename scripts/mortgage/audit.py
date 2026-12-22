#!/usr/bin/env python3

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path.cwd()

ORIG = ROOT / "sample_2012" / "sample_orig_2012.txt"
PERF = ROOT / "sample_2012" / "sample_perf_2012.txt"

OUT = (
    ROOT
    / "results"
    / "finance_application"
    / "freddie2012_termination_audit"
)

OUT.mkdir(parents=True, exist_ok=True)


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

PERF_COLS = [
    "loan_id",
    "period",
    "current_actual_upb",
    "delinquency_status",
    "loan_age",
    "remaining_months_to_maturity",
    "defect_settlement_date",
    "modification_flag",
    "zero_balance_code",
    "zero_balance_effective_date",
    "current_interest_rate",
    "current_non_interest_bearing_upb",
    "ddlpi",
    "mi_recoveries",
    "net_sales_proceeds",
    "non_mi_recoveries",
    "total_expenses",
    "legal_costs",
    "maintenance_preservation_costs",
    "taxes_insurance",
    "misc_expenses",
    "actual_loss",
    "cumulative_modification_costs",
    "interest_rate_step_indicator",
    "payment_deferral_flag",
    "estimated_ltv",
    "zero_balance_removal_upb",
    "delinquent_accrued_interest",
    "delinquency_due_to_disaster",
    "borrower_assistance_plan",
    "current_period_modification_costs",
    "current_interest_bearing_upb",
    "mi_cancellation_indicator",
    "servicer_name",
    "bankruptcy_cramdown_costs",
]

assert len(ORIG_COLS) == 31
assert len(PERF_COLS) == 35


HORIZONS = [6, 12, 24, 36, 48, 60]

ZERO_LABELS = {
    "01": "Prepaid or matured (voluntary payoff)",
    "02": "Third party sale",
    "03": "Short sale or charge off",
    "09": "REO disposition",
    "15": "Whole loan sale",
    "16": "Reperforming loan securitization",
    "96": "Confirmed underwriting/servicing defect",
}


def clean(x):
    if x is None:
        return ""
    return str(x).strip()


def parse_yyyymm(value):
    value = clean(value)

    if not value:
        return None

    try:
        x = int(float(value))
    except Exception:
        return None

    year = x // 100
    month = x % 100

    if not (1900 <= year <= 2100):
        return None

    if not (1 <= month <= 12):
        return None

    return year, month


def month_index(value):
    parsed = parse_yyyymm(value)

    if parsed is None:
        return None

    year, month = parsed

    return year * 12 + month - 1


def elapsed_month(value, first_payment):
    x = month_index(value)
    f = month_index(first_payment)

    if x is None or f is None:
        return None

    return (x - f) + 1



print()
print("=" * 120)
print("1. LOAD ORIGINATION DATA")
print("=" * 120)

orig = {}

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

        loan_id = clean(
            rec["loan_id"]
        )

        if not loan_id:
            continue

        orig[loan_id] = rec


print(
    "Origination loans:",
    f"{len(orig):,}",
)



print()
print("=" * 120)
print("2. STREAM MONTHLY PERFORMANCE")
print("=" * 120)


def blank_state():
    return {
        "first_period": None,
        "last_period": None,
        "last_month": None,

        "zero_balance_code": None,
        "zero_balance_period": None,
        "zero_balance_month": None,

        "performance_rows": 0,
    }


state = defaultdict(
    blank_state
)

rows = 0


with PERF.open(
    "r",
    encoding="utf-8",
    errors="replace",
) as handle:

    reader = csv.reader(
        handle,
        delimiter="|",
    )

    for row in reader:

        rows += 1

        if len(row) != 35:
            raise RuntimeError(
                f"Unexpected performance width: {len(row)}"
            )

        loan_id = clean(
            row[0]
        )

        if loan_id not in orig:
            raise RuntimeError(
                f"Performance loan not in origination: {loan_id}"
            )

        period = clean(
            row[1]
        )

        zcode = clean(
            row[8]
        )

        zdate = clean(
            row[9]
        )

        first_payment = clean(
            orig[loan_id][
                "first_payment_date"
            ]
        )

        t = elapsed_month(
            period,
            first_payment,
        )

        s = state[
            loan_id
        ]

        s[
            "performance_rows"
        ] += 1


        if s["first_period"] is None:
            s["first_period"] = period


        s["last_period"] = period

        if t is not None:

            if (
                s["last_month"] is None
                or
                t > s["last_month"]
            ):
                s["last_month"] = t


        if zcode:

            effective = (
                zdate
                if zdate
                else period
            )

            zt = elapsed_month(
                effective,
                first_payment,
            )

            if (
                s["zero_balance_month"] is None
                or
                (
                    zt is not None
                    and
                    zt
                    <
                    s["zero_balance_month"]
                )
            ):

                s["zero_balance_code"] = zcode
                s["zero_balance_period"] = effective
                s["zero_balance_month"] = zt


print(
    "Performance rows:",
    f"{rows:,}",
)

print(
    "Loans with performance:",
    f"{len(state):,}",
)



print()
print("=" * 120)
print("3. CONSTRUCT TERMINATION TABLE")
print("=" * 120)


loan_rows = []


for loan_id, rec in orig.items():

    s = state[
        loan_id
    ]

    first_payment = clean(
        rec[
            "first_payment_date"
        ]
    )

    maturity = clean(
        rec[
            "maturity_date"
        ]
    )

    maturity_month = elapsed_month(
        maturity,
        first_payment,
    )

    zcode = s[
        "zero_balance_code"
    ]

    zmonth = s[
        "zero_balance_month"
    ]


    is_zbc01 = (
        zcode == "01"
    )



    early_voluntary_payoff = False
    contractual_maturity = False

    if (
        is_zbc01
        and
        zmonth is not None
        and
        maturity_month is not None
    ):

        if (
            zmonth
            <
            maturity_month
        ):
            early_voluntary_payoff = True

        else:
            contractual_maturity = True


    loan_rows.append({
        "loan_id":
            loan_id,

        "first_payment_date":
            first_payment,

        "maturity_date":
            maturity,

        "original_loan_term":
            clean(
                rec[
                    "original_loan_term"
                ]
            ),

        "maturity_month_from_first_payment":
            maturity_month,

        "last_performance_month":
            s[
                "last_month"
            ],

        "zero_balance_code":
            zcode,

        "zero_balance_period":
            s[
                "zero_balance_period"
            ],

        "zero_balance_month":
            zmonth,

        "early_voluntary_payoff":
            int(
                early_voluntary_payoff
            ),

        "contractual_maturity":
            int(
                contractual_maturity
            ),
    })


loans = pd.DataFrame(
    loan_rows
)


loans.to_csv(
    OUT
    / "loan_termination_audit.csv.gz",
    index=False,
    compression="gzip",
)


print(
    "Loan rows:",
    f"{len(loans):,}",
)



print()
print("=" * 120)
print("4. ORIGINAL LOAN TERM DISTRIBUTION")
print("=" * 120)


term = pd.to_numeric(
    loans[
        "original_loan_term"
    ],
    errors="coerce",
)


term_summary = (
    term
    .value_counts(
        dropna=False
    )
    .sort_index()
    .rename_axis(
        "original_loan_term"
    )
    .reset_index(
        name="n"
    )
)


term_summary[
    "fraction"
] = (
    term_summary[
        "n"
    ]
    /
    len(
        loans
    )
)


term_summary.to_csv(
    OUT
    / "original_loan_term_distribution.csv",
    index=False,
)


print(
    term_summary.to_string(
        index=False,
        formatters={
            "fraction":
                lambda x:
                    f"{100*x:6.2f}%"
        },
    )
)


print()
print(
    "Loans with contractual term <= 60 months:",
    int(
        (
            term <= 60
        ).sum()
    ),
)



print()
print("=" * 120)
print("5. ZBC01 DECOMPOSITION")
print("=" * 120)


z01 = (
    loans[
        loans[
            "zero_balance_code"
        ]
        ==
        "01"
    ]
    .copy()
)


print(
    "All ZBC01:",
    f"{len(z01):,}",
)

print(
    "Classified early voluntary payoff:",
    f"{z01['early_voluntary_payoff'].sum():,}",
)

print(
    "Classified contractual maturity:",
    f"{z01['contractual_maturity'].sum():,}",
)

print(
    "Unable to classify:",
    f"{len(z01) - z01['early_voluntary_payoff'].sum() - z01['contractual_maturity'].sum():,}",
)


z01_60 = (
    z01[
        z01[
            "zero_balance_month"
        ].notna()
        &
        (
            z01[
                "zero_balance_month"
            ]
            <= 60
        )
    ]
)


print()
print(
    "ZBC01 within first 60 months:",
    f"{len(z01_60):,}",
)

print(
    "Early payoff within first 60 months:",
    f"{z01_60['early_voluntary_payoff'].sum():,}",
)

print(
    "Contractual maturity within first 60 months:",
    f"{z01_60['contractual_maturity'].sum():,}",
)



print()
print("=" * 120)
print("6. ANY-ZERO-BALANCE TERMINATION BY HORIZON")
print("=" * 120)


hrows = []


for h in HORIZONS:

    event = (
        loans[
            "zero_balance_month"
        ].notna()
        &
        (
            loans[
                "zero_balance_month"
            ]
            <= h
        )
    )


    voluntary = (
        event
        &
        (
            loans[
                "zero_balance_code"
            ]
            == "01"
        )
    )


    credit = (
        event
        &
        loans[
            "zero_balance_code"
        ].isin(
            [
                "02",
                "03",
                "09",
            ]
        )
    )


    other = (
        event
        &
        ~loans[
            "zero_balance_code"
        ].isin(
            [
                "01",
                "02",
                "03",
                "09",
            ]
        )
    )


    event_free_observed = (
        ~event
        &
        loans[
            "last_performance_month"
        ].notna()
        &
        (
            loans[
                "last_performance_month"
            ]
            >= h
        )
    )


    unexplained_early_end = (
        ~event
        &
        (
            loans[
                "last_performance_month"
            ].isna()
            |
            (
                loans[
                    "last_performance_month"
                ]
                <
                h
            )
        )
    )


    hrows.append({
        "horizon_months":
            h,

        "n":
            len(
                loans
            ),

        "any_termination_n":
            int(
                event.sum()
            ),

        "any_termination_rate":
            float(
                event.mean()
            ),

        "zbc01_n":
            int(
                voluntary.sum()
            ),

        "zbc01_share_of_terminations":
            (
                float(
                    voluntary.sum()
                    /
                    event.sum()
                )
                if event.sum()
                else np.nan
            ),

        "credit_termination_n":
            int(
                credit.sum()
            ),

        "other_termination_n":
            int(
                other.sum()
            ),

        "event_free_observed_n":
            int(
                event_free_observed.sum()
            ),

        "unexplained_early_end_n":
            int(
                unexplained_early_end.sum()
            ),
    })


horizon = pd.DataFrame(
    hrows
)


horizon.to_csv(
    OUT
    / "termination_by_horizon.csv",
    index=False,
)


print(
    horizon.to_string(
        index=False,
        formatters={
            "any_termination_rate":
                lambda x:
                    f"{100*x:6.2f}%",

            "zbc01_share_of_terminations":
                lambda x:
                    f"{100*x:6.2f}%",
        },
    )
)



print()
print("=" * 120)
print("7. TERMINATION COMPOSITION WITHIN 60 MONTHS")
print("=" * 120)


term60 = loans[
    loans[
        "zero_balance_month"
    ].notna()
    &
    (
        loans[
            "zero_balance_month"
        ]
        <= 60
    )
].copy()


composition = (
    term60[
        "zero_balance_code"
    ]
    .value_counts()
    .rename_axis(
        "zero_balance_code"
    )
    .reset_index(
        name="n"
    )
)


composition[
    "label"
] = (
    composition[
        "zero_balance_code"
    ]
    .map(
        ZERO_LABELS
    )
    .fillna(
        "Other / unknown"
    )
)


composition[
    "share_of_terminations"
] = (
    composition[
        "n"
    ]
    /
    len(
        term60
    )
)


composition.to_csv(
    OUT
    / "termination_composition_60m.csv",
    index=False,
)


print(
    composition[
        [
            "zero_balance_code",
            "label",
            "n",
            "share_of_terminations",
        ]
    ].to_string(
        index=False,
        formatters={
            "share_of_terminations":
                lambda x:
                    f"{100*x:6.2f}%"
        },
    )
)



print()
print("=" * 120)
print("8. CANDIDATE 60-MONTH TERMINATION SURVIVAL DATASET")
print("=" * 120)


candidate_rows = []


for _, row in loans.iterrows():

    zt = row[
        "zero_balance_month"
    ]

    last_t = row[
        "last_performance_month"
    ]


    if (
        pd.notna(
            zt
        )
        and
        float(
            zt
        )
        <= 60
    ):

        time = float(
            zt
        )

        event = 1

        endpoint = (
            "zero_balance_"
            +
            str(
                row[
                    "zero_balance_code"
                ]
            )
        )


    elif (
        pd.notna(
            last_t
        )
        and
        float(
            last_t
        )
        >= 60
    ):

        time = 60.0

        event = 0

        endpoint = (
            "administrative_60m"
        )


    else:

        time = (
            float(
                last_t
            )
            if pd.notna(
                last_t
            )
            else np.nan
        )

        event = 0

        endpoint = (
            "unexpected_early_censoring"
        )


    candidate_rows.append({
        "loan_id":
            row[
                "loan_id"
            ],

        "time":
            time,

        "event":
            event,

        "endpoint_type":
            endpoint,
    })


candidate = pd.DataFrame(
    candidate_rows
)


candidate.to_csv(
    OUT
    / "candidate_termination_survival_60m.csv.gz",
    index=False,
    compression="gzip",
)


endpoint_summary = (
    candidate[
        "endpoint_type"
    ]
    .value_counts(
        dropna=False
    )
    .rename_axis(
        "endpoint_type"
    )
    .reset_index(
        name="n"
    )
)


endpoint_summary[
    "fraction"
] = (
    endpoint_summary[
        "n"
    ]
    /
    len(
        candidate
    )
)


endpoint_summary.to_csv(
    OUT
    / "candidate_endpoint_summary.csv",
    index=False,
)


print(
    endpoint_summary.to_string(
        index=False,
        formatters={
            "fraction":
                lambda x:
                    f"{100*x:6.2f}%"
        },
    )
)



events60 = int(
    candidate[
        "event"
    ].sum()
)

unexpected = int(
    (
        candidate[
            "endpoint_type"
        ]
        ==
        "unexpected_early_censoring"
    ).sum()
)

z01_terminations = int(
    (
        term60[
            "zero_balance_code"
        ]
        ==
        "01"
    ).sum()
)

share_z01 = (
    z01_terminations
    /
    len(
        term60
    )
    if len(
        term60
    )
    else np.nan
)


print()
print("=" * 120)
print("9. APPLICATION GATE")
print("=" * 120)

print(
    f"Loans:                                      {len(candidate):,}"
)

print(
    f"Any zero-balance terminations by 60m:       {events60:,} "
    f"({100*events60/len(candidate):.2f}%)"
)

print(
    f"ZBC01 share of 60m terminations:             {100*share_z01:.2f}%"
)

print(
    f"Unexpected early censoring without ZBC:      {unexpected:,} "
    f"({100*unexpected/len(candidate):.4f}%)"
)

print(
    f"ZBC01 <=60 classified contractual maturity:  "
    f"{int(z01_60['contractual_maturity'].sum()):,}"
)

print(
    f"ZBC01 <=60 classified early payoff:          "
    f"{int(z01_60['early_voluntary_payoff'].sum()):,}"
)


summary = {
    "dataset":
        "Freddie Mac SFLLD sample 2012",

    "status":
        "AUDIT_ONLY_NOT_FROZEN",

    "candidate_endpoint":
        "time to any zero-balance termination within 60 months",

    "n_loans":
        int(
            len(
                candidate
            )
        ),

    "events_by_60m":
        events60,

    "events_rate_by_60m":
        float(
            events60
            /
            len(
                candidate
            )
        ),

    "zbc01_share_of_terminations_by_60m":
        float(
            share_z01
        ),

    "unexpected_early_censoring":
        unexpected,

    "zbc01_contractual_maturity_by_60m":
        int(
            z01_60[
                "contractual_maturity"
            ].sum()
        ),

    "zbc01_early_payoff_by_60m":
        int(
            z01_60[
                "early_voluntary_payoff"
            ].sum()
        ),
}


with (
    OUT
    / "termination_endpoint_audit.json"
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
print("AUDIT COMPLETE — NO MODEL FIT")
print("=" * 120)

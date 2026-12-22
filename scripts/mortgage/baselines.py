#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

DATASET = "Freddie2012"
SEEDS = [1, 2, 3, 4, 5]

SOURCE_RELATIVE = (
    "results/finance_application/"
    "freddie2012_proposed"
)

FROZEN_MIN_LEAF = 1000

FREEZE = (
    ROOT
    / "configs"
    / "freddie2012_protocol.json"
)

CANONICAL = (
    ROOT
    / "results"
    / "finance_application"
    / "freddie2012_cohort"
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


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


sys.path.insert(0, str(ROOT / "scripts/baselines"))

def verify():

    fsha = sha256(FREEZE)
    csha = sha256(CANONICAL)

    print("freeze SHA256:   ", fsha)
    print("canonical SHA256:", csha)

    from cohort import check
    check(FREEZE, CANONICAL)

    source = ROOT / SOURCE_RELATIVE

    for seed in SEEDS:

        for stage in [
            "selection_prepared",
            "final_prepared",
        ]:

            p = (
                source
                / f"seed{seed}"
                / stage
            )

            required = [
                "metadata.json",
                "train_multihorizon.csv",
                "test_multihorizon.csv",
                "train_reference.csv",
                "test_reference.csv",
            ]

            missing = [
                x
                for x in required
                if not (
                    p / x
                ).is_file()
            ]

            if missing:
                raise RuntimeError(
                    f"seed {seed} {stage}: "
                    f"missing {missing}"
                )

    print("Frozen prepared data: VERIFIED")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--method",
        required=True,
        choices=[
            "cox-rsf",
            "surtree",
            "osst",
        ],
    )

    parser.add_argument(
        "--output-root",
        required=True,
    )

    args = parser.parse_args()

    verify()

    if args.method == "cox-rsf":

        import cox_rsf as mod

        mod.DATASETS = [DATASET]
        mod.SEEDS = list(SEEDS)

        mod.ROOT_CANDIDATES[
            DATASET
        ] = [
            SOURCE_RELATIVE
        ]

        sys.argv = [
            "baselines/cox_rsf.py",
            "--out-root",
            args.output_root,
        ]

        mod.main()

    elif args.method == "surtree":

        import surtree as mod

        mod.DATASETS = [DATASET]
        mod.SEEDS = list(SEEDS)

        mod.CANONICAL_ROOTS[
            DATASET
        ] = [
            SOURCE_RELATIVE
        ]

        mod.MIN_LEAF[
            DATASET
        ] = FROZEN_MIN_LEAF

        sys.argv = [
            "baselines/surtree.py",
            "--output-root",
            args.output_root,
        ]

        mod.main()

    elif args.method == "osst":

        import sparse as mod

        mod.DATASETS = [DATASET]
        mod.SEEDS = list(SEEDS)

        mod.CANONICAL_ROOTS[
            DATASET
        ] = [
            SOURCE_RELATIVE
        ]

        mod.MIN_LEAF[
            DATASET
        ] = FROZEN_MIN_LEAF

        sys.argv = [
            "baselines/sparse.py",
            "--output-root",
            args.output_root,
        ]

        mod.main()


if __name__ == "__main__":
    main()

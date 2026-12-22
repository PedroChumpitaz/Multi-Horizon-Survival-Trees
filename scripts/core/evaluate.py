#!/usr/bin/env python3
"""Evaluate multi-horizon prediction CSV files produced by the pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from common import (
    evaluate_prediction_frame,
    parse_float_list,
    read_json,
    write_json,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--time-weights", default=None)
    parser.add_argument(
        "--metadata",
        type=Path,
        default=None,
        help="metadata.json from prepare_multihorizon_ipcw.py; used when time weights are omitted.",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--monotonic-tolerance", type=float, default=1e-12)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    alpha = parse_float_list(args.time_weights)
    if not alpha:
        if args.metadata is None:
            raise ValueError("Provide --time-weights or --metadata.")
        metadata = read_json(args.metadata)
        alpha = [float(value) for value in metadata["time_weights"]]

    frame = pd.read_csv(args.predictions)
    metrics = evaluate_prediction_frame(
        frame,
        alpha,
        monotonic_tolerance=args.monotonic_tolerance,
    )
    metrics["prediction_file"] = str(args.predictions.resolve())
    metrics["time_weights"] = alpha

    if args.output_json:
        write_json(args.output_json, metrics)
    print(json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)

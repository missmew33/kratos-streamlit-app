#!/usr/bin/env python3
"""Sensitivity analyses for the substantive KRATOS G=4 measurement regime.

Input is a record-level demographic audit produced by kratos_analyze_csv.py.
No licensed source data are stored in the repository.

The script provides two diagnostics:
1. stratified stochastic imputation of unresolved gender, conditional on the
   observed female/male distribution within each known region;
2. matched-size resampling of documents before KRATOS computation.

The imputation is a measurement-sensitivity scenario, not an estimate of an
individual author's self-identified gender.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

# The procedures live in kratos_sensitivity (Phase 2); this script keeps its CLI
# and outputs unchanged (tests/test_sensitivity.py checks the regression).
from kratos_sensitivity import (  # noqa: F401  (re-exported for backwards compatibility)
    METRICS,
    matched_size_sensitivity,
    stratified_gender_sensitivity,
    summarise,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audit_csv", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("kratos_g4_sensitivity"))
    parser.add_argument("--weight-col", default="Cited by")
    parser.add_argument("--year-col", default="Year")
    parser.add_argument("--year-min", type=int, default=None)
    parser.add_argument("--year-max", type=int, default=2025)
    parser.add_argument("--matched-n", type=int, default=None)
    parser.add_argument("--B", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260831)
    args = parser.parse_args()

    df = pd.read_csv(args.audit_csv)
    if args.year_min is not None:
        years = pd.to_numeric(df[args.year_col], errors="coerce")
        df = df[(years >= args.year_min) & (years <= args.year_max)].copy()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    imputation_draws, probabilities = stratified_gender_sensitivity(
        df, B=args.B, seed=args.seed, weight_col=args.weight_col
    )
    imputation_draws.to_csv(args.output_dir / "gender_sensitivity_draws.csv", index=False)
    summarise(imputation_draws).to_csv(
        args.output_dir / "gender_sensitivity_summary.csv", index=False
    )
    probabilities.to_csv(args.output_dir / "gender_sensitivity_probabilities.csv", index=False)

    if args.matched_n is not None:
        matched = matched_size_sensitivity(
            df,
            n=args.matched_n,
            B=args.B,
            seed=args.seed + 1,
            weight_col=args.weight_col,
        )
        matched.to_csv(args.output_dir / "matched_size_draws.csv", index=False)
        summarise(matched).to_csv(args.output_dir / "matched_size_summary.csv", index=False)


if __name__ == "__main__":
    main()

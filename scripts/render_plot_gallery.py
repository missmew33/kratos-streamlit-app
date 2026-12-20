"""Render the KRATOS figures from SYNTHETIC data (no Scopus records).

Builds three synthetic, pre-enriched corpora (KRATOS audit fields plus a
``Cited by`` column), runs them through ``kratos_core`` / ``kratos_diagnostics``
and exports every figure in ``kratos_plots`` as PNG. Optionally writes the
synthetic CSVs so they can be uploaded to the Streamlit app for a visual check.

Usage::

    python scripts/render_plot_gallery.py --out docs/figures [--csv-dir /tmp/synthetic]
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kratos_core import compute_citation_concentration, compute_kratos_fixed_g  # noqa: E402
from kratos_diagnostics import (  # noqa: E402
    NULL_METRICS,
    permutation_null_resolved,
    summarise_permutation_null,
)
from kratos_plots import (  # noqa: E402
    COMPONENTS,
    imputation_bounds_figure,
    imputation_distribution_figure,
    lambda_sensitivity_figure,
    specification_curve_figure,
    component_comparison_figure,
    coverage_funnel_counts,
    coverage_funnel_figure,
    figure_to_bytes,
    lorenz_figure,
    null_distribution_figure,
    share_comparison_figure,
)
from kratos_sensitivity import run_sensitivity  # noqa: E402

GENDERS = ("female", "male", "unknown")
REGIONS = ("Global North", "Global South", "unknown")

# (n, P(gender), P(region), citation scale per cell) for each synthetic corpus.
SPECS = {
    "Synthetic corpus A": (900, (0.38, 0.52, 0.10), (0.70, 0.24, 0.06), 1.0),
    "Synthetic corpus B": (600, (0.46, 0.44, 0.10), (0.48, 0.44, 0.08), 0.8),
    "Synthetic corpus C": (750, (0.30, 0.58, 0.12), (0.82, 0.12, 0.06), 1.3),
    # Small corpus whose early publication years are sparse (exercises the post hoc
    # 3-year windows of amendment 2026-12-20b).
    "Synthetic corpus D": (110, (0.36, 0.40, 0.24), (0.62, 0.34, 0.04), 1.1),
}
SPARSE_EARLY_YEARS = {"Synthetic corpus D"}


def synthetic_corpus(n: int, p_gender, p_region, scale: float, seed: int, *, sparse_early_years: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    gender = rng.choice(GENDERS, size=n, p=p_gender)
    region = rng.choice(REGIONS, size=n, p=p_region)
    boost = np.where(region == "Global North", 1.6, 1.0) * np.where(gender == "male", 1.3, 1.0)
    cites = np.floor(rng.lognormal(mean=1.2, sigma=1.25, size=n) * boost * scale).astype(int)
    # Publication year with an age effect on citations, so the year-normalised
    # specifications of the sensitivity page differ from raw citations.
    if sparse_early_years:
        years = np.arange(2012, 2025)
        p_year = np.arange(1, years.size + 1) ** 2.0
        year = rng.choice(years, size=n, p=p_year / p_year.sum())
    else:
        year = rng.integers(2012, 2025, size=n)
    cites = np.floor(cites * (1 + (2024 - year) / 10)).astype(int)
    return pd.DataFrame(
        {
            "gender_category": gender,
            "region": region,
            "group": [f"{g} x {r}" for g, r in zip(gender, region)],
            "Year": year,
            "Cited by": cites,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("docs/figures"))
    parser.add_argument("--csv-dir", type=Path, default=None)
    parser.add_argument("--B", type=int, default=5000)
    parser.add_argument("--imputation-B", type=int, default=1000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    corpora = {
        name: synthetic_corpus(n, pg, pr, scale, seed=20260831 + i, sparse_early_years=name in SPARSE_EARLY_YEARS)
        for i, (name, (n, pg, pr, scale)) in enumerate(SPECS.items())
    }
    if args.csv_dir:
        args.csv_dir.mkdir(parents=True, exist_ok=True)
        for name, frame in corpora.items():
            frame.to_csv(args.csv_dir / f"{name.replace(' ', '_')}.csv", index=False)

    def save(fig, stem: str) -> None:
        (args.out / f"{stem}.png").write_bytes(figure_to_bytes(fig, "png"))
        print("wrote", args.out / f"{stem}.png")

    first_name, first = next(iter(corpora.items()))
    table, _ = compute_kratos_fixed_g(first, weight_col="Cited by")
    save(share_comparison_figure(table), "1_shares_by_cell")

    summaries = []
    for name, frame in corpora.items():
        _, details = compute_kratos_fixed_g(frame, weight_col="Cited by")
        summaries.append({"Corpus": name, **{c: details[c] for c in COMPONENTS}})
    save(component_comparison_figure(pd.DataFrame(summaries)), "2_components_by_corpus")

    save(coverage_funnel_figure(coverage_funnel_counts(first)), "3_coverage_funnel")

    concentration = compute_citation_concentration(first["Cited by"])
    save(lorenz_figure(first["Cited by"], concentration), "4_lorenz")

    observed, draws = permutation_null_resolved(first, B=args.B, seed=20260831, weight_col="Cited by")
    summary = summarise_permutation_null(observed, draws)
    for metric in NULL_METRICS:
        save(null_distribution_figure(draws, summary, metric), f"5_null_{metric}")
    print(f"({first_name}; B={args.B})")

    results = run_sensitivity(
        corpora, B=args.imputation_B, seed=20260831, weight_col="Cited by", year_col="Year", post_hoc=True
    )
    save(lambda_sensitivity_figure(results["lambda"]), "6_sensitivity_lambda")
    save(
        imputation_distribution_figure(
            results["imputation_draws"],
            results["imputation_summary"],
            share_ranking_changed=results["imputation_share_ranking_changed"],
        ),
        "7_sensitivity_imputation",
    )
    save(specification_curve_figure(results["specifications"][first_name], corpus=first_name), "8_specification_curve")
    save(
        imputation_bounds_figure(
            results["imputation_draws"],
            results["imputation_summary"],
            bootstrap=results["bootstrap"],
            bounds=results["bounds"],
            share_ranking_changed=results["imputation_share_ranking_changed"],
        ),
        "9_post_hoc_imputation_bounds",
    )
    save(
        specification_curve_figure(results["specifications"]["Synthetic corpus D"], corpus="Synthetic corpus D"),
        "10_post_hoc_specification_curve",
    )
    print("stability:", results["stability"])
    print("post hoc spec changes:", results["post_hoc_multiverse_specifications_changing_ranking"])
    print(results["sparse_years"].to_string(index=False))
    print(results["bootstrap_pairs"].round(4).to_string(index=False))
    print(results["lambda_ranking"][["lambda", "ranking", "reversals_vs_previous"]].to_string(index=False))


if __name__ == "__main__":
    main()

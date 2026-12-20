"""Exploratory sensitivity analyses for KRATOS (Phase 2, see docs/analysis_plan.md).

This module adds NEW functions only. Every metric is computed by the existing
``kratos_core`` / ``kratos_diagnostics`` functions; nothing here redefines H'D,
H'C, KCDI, P or KJI. The analyses describe how the published diagnostics depend
on analyst choices (lambda, treatment of unresolved metadata, citation weighting);
they are not confidence intervals and not rankings of epistemic justice. Gender
is a metadata-derived proxy, not self-identified gender.
"""

from __future__ import annotations

from typing import Dict, Iterator, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from kratos_core import compute_kratos_fixed_g

# Fixed by docs/analysis_plan.md (2026-12-20).
LAMBDA_GRID: Tuple[float, ...] = tuple(round(i / 10, 1) for i in range(11))
PRIMARY_LAMBDA = 0.5
IMPUTATION_B = 1000
SENSITIVITY_SEED = 20260831
TIE_TOLERANCE = 1e-9

# Metrics reported by the (former) scripts/kratos_g4_sensitivity.py.
METRICS = [
    "demographic_coverage",
    "H_D_prime",
    "H_C_prime",
    "KCDI",
    "P",
    "R",
    "KJI",
]


# ---------------------------------------------------------------------------
# Moved unchanged from scripts/kratos_g4_sensitivity.py (regression-tested).
# ---------------------------------------------------------------------------


def summarise(draws: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in METRICS:
        rows.append(
            {
                "metric": metric,
                "median": draws[metric].median(),
                "p025": draws[metric].quantile(0.025),
                "p975": draws[metric].quantile(0.975),
            }
        )
    return pd.DataFrame(rows)


def _stratified_gender_probabilities(df: pd.DataFrame) -> Dict[str, float]:
    """Observed resolved female share per known region (0.5 if a region has none)."""
    probabilities: dict[str, float] = {}
    for region in ("Global North", "Global South"):
        resolved = df[(df["region"] == region) & df["gender_category"].isin(["female", "male"])]
        probabilities[region] = (
            float((resolved["gender_category"] == "female").mean()) if len(resolved) else 0.5
        )
    return probabilities


def _iter_imputed_gender(
    df: pd.DataFrame,
    probabilities: Mapping[str, float],
    B: int,
    rng: np.random.Generator,
) -> Iterator[Tuple[int, pd.Series]]:
    """Yield (draw, imputed gender) using the original random-number sequence."""
    for draw in range(B):
        gender = df["gender_category"].copy()
        for region, p_female in probabilities.items():
            mask = (df["region"] == region) & (gender == "unknown")
            gender.loc[mask] = np.where(
                rng.random(int(mask.sum())) < p_female,
                "female",
                "male",
            )
        yield draw, gender


def stratified_gender_sensitivity(
    df: pd.DataFrame,
    *,
    B: int,
    seed: int,
    weight_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Impute only unresolved gender for records with known GN/GS geography.

    Within each region, female/male draws follow the observed resolved-gender
    proportion in that corpus. Geography-unknown records remain unresolved.
    """
    rng = np.random.default_rng(seed)
    probabilities = _stratified_gender_probabilities(df)

    rows = []
    for draw, gender in _iter_imputed_gender(df, probabilities, B, rng):
        work = df.copy()
        work["group_sensitivity"] = gender.astype(str) + " x " + work["region"].astype(str)
        _, details = compute_kratos_fixed_g(
            work,
            group_col="group_sensitivity",
            weight_col=weight_col,
        )
        rows.append({"draw": draw, **{metric: details[metric] for metric in METRICS}})

    probability_table = pd.DataFrame(
        [
            {"region": region, "observed_resolved_female_share": p}
            for region, p in probabilities.items()
        ]
    )
    return pd.DataFrame(rows), probability_table


def matched_size_sensitivity(
    df: pd.DataFrame,
    *,
    n: int,
    B: int,
    seed: int,
    weight_col: str,
) -> pd.DataFrame:
    """Sample documents without replacement before G=4 computation."""
    if n > len(df):
        raise ValueError(f"matched n={n} exceeds corpus size {len(df)}")
    rng = np.random.default_rng(seed)
    rows = []
    for draw in range(B):
        if n == len(df):
            sample = df
        else:
            idx = rng.choice(df.index.to_numpy(), size=n, replace=False)
            sample = df.loc[idx]
        _, details = compute_kratos_fixed_g(sample, weight_col=weight_col)
        rows.append({"draw": draw, **{metric: details[metric] for metric in METRICS}})
    return pd.DataFrame(rows)

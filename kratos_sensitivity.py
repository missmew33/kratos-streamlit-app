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


# ---------------------------------------------------------------------------
# Ranking helpers (definitions fixed in docs/analysis_plan.md).
# ---------------------------------------------------------------------------


def _pair_sign(values: Mapping[str, float], a: str, b: str, tol: float = TIE_TOLERANCE) -> int:
    """+1 if a ranks above b, -1 if below, 0 for a tie (|difference| < tol)."""
    diff = float(values[a]) - float(values[b])
    if abs(diff) < tol:
        return 0
    return 1 if diff > 0 else -1


def ranking(values: Mapping[str, float]) -> list[str]:
    """Corpora ordered by value, highest first (name breaks exact ties)."""
    return sorted(values, key=lambda name: (-float(values[name]), str(name)))


def ranking_label(values: Mapping[str, float], tol: float = TIE_TOLERANCE) -> str:
    order = ranking(values)
    if not order:
        return ""
    parts = [str(order[0])]
    for prev, cur in zip(order, order[1:]):
        parts.append(("= " if _pair_sign(values, prev, cur, tol) == 0 else "> ") + str(cur))
    return " ".join(parts)


def reversed_pairs(
    values: Mapping[str, float], reference: Mapping[str, float], tol: float = TIE_TOLERANCE
) -> list[Tuple[str, str]]:
    """Pairs whose strict order is opposite in ``values`` and ``reference``.

    Ties on either side are never counted as reversals. Pairs are returned in the
    reference order (higher first).
    """
    names = ranking(reference)
    out = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ref = _pair_sign(reference, a, b, tol)
            new = _pair_sign(values, a, b, tol)
            if ref != 0 and new != 0 and ref != new:
                out.append((a, b))
    return out


def _pairs_text(pairs: Sequence[Tuple[str, str]]) -> str:
    return "; ".join(f"{a} ↔ {b}" for a, b in pairs)


# ---------------------------------------------------------------------------
# 1. Lambda sensitivity
# ---------------------------------------------------------------------------


def lambda_sensitivity(
    corpora: Mapping[str, pd.DataFrame],
    *,
    group_col: str = "group",
    weight_col: str = "Cited by",
    grid: Sequence[float] = LAMBDA_GRID,
) -> pd.DataFrame:
    """KRATOS components for every lambda in ``grid`` and every corpus.

    Each row is ``compute_kratos_fixed_g`` evaluated at one lambda on the primary
    resolved set (exclusion of unresolved metadata, given weights).
    """
    rows = []
    for name, frame in corpora.items():
        for lam in grid:
            _, details = compute_kratos_fixed_g(
                frame, group_col=group_col, weight_col=weight_col, lambda_param=float(lam)
            )
            rows.append(
                {
                    "corpus": name,
                    "lambda": float(lam),
                    "H_D_prime": details["H_D_prime"],
                    "H_C_prime": details["H_C_prime"],
                    "P": details["P"],
                    "KCDI": details["KCDI"],
                    "KJI": details["KJI"],
                    "is_primary_lambda": bool(np.isclose(lam, PRIMARY_LAMBDA)),
                }
            )
    return pd.DataFrame(rows)


def ranking_by_lambda(
    table: pd.DataFrame, *, metric: str = "KJI", primary_lambda: float = PRIMARY_LAMBDA
) -> pd.DataFrame:
    """Cross-corpus ranking at each lambda and where it reverses.

    ``reversals_vs_previous`` lists pairs whose order differs from the previous
    grid value; ``reversals_vs_primary`` lists pairs whose order differs from the
    ranking at the primary lambda.
    """
    lambdas = sorted(table["lambda"].unique())
    by_lambda = {
        lam: dict(zip(sub["corpus"], sub[metric]))
        for lam, sub in table.groupby("lambda")
    }
    primary_key = min(lambdas, key=lambda lam: abs(lam - primary_lambda))
    primary = by_lambda[primary_key]
    rows = []
    previous: Optional[Mapping[str, float]] = None
    for lam in lambdas:
        values = by_lambda[lam]
        vs_prev = reversed_pairs(values, previous) if previous is not None else []
        vs_primary = reversed_pairs(values, primary)
        rows.append(
            {
                "lambda": float(lam),
                "ranking": ranking_label(values),
                "same_as_primary": not vs_primary,
                "reversals_vs_previous": _pairs_text(vs_prev),
                "reversals_vs_primary": _pairs_text(vs_primary),
                "is_primary_lambda": bool(np.isclose(lam, primary_lambda)),
            }
        )
        previous = values
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Unresolved metadata: stratified gender imputation across corpora
# ---------------------------------------------------------------------------


def imputation_sensitivity(
    corpora: Mapping[str, pd.DataFrame],
    *,
    B: int = IMPUTATION_B,
    seed: int = SENSITIVITY_SEED,
    group_col: str = "group",
    weight_col: str = "Cited by",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Observed (exclusion) KJI versus KJI under stratified gender imputation.

    For each corpus, ``stratified_gender_sensitivity`` is run with the same seed
    (as the original script does per file), so draw ``d`` of every corpus is
    paired by index for ranking comparisons. Returns (summary, draws) where
    ``draws`` has one row per corpus and draw with the METRICS columns.
    """
    summaries = []
    all_draws = []
    for name, frame in corpora.items():
        _, observed = compute_kratos_fixed_g(frame, group_col=group_col, weight_col=weight_col)
        draws, _ = stratified_gender_sensitivity(frame, B=B, seed=seed, weight_col=weight_col)
        n_imputed = int(
            (
                frame["region"].isin(["Global North", "Global South"])
                & (frame["gender_category"] == "unknown")
            ).sum()
        )
        kji = draws["KJI"]
        summaries.append(
            {
                "corpus": name,
                "B": int(B),
                "seed": int(seed),
                "n_documents": int(len(frame)),
                "n_gender_imputed_per_draw": n_imputed,
                "observed_coverage": observed["demographic_coverage"],
                "imputed_coverage": float(draws["demographic_coverage"].median()),
                "observed_KJI": observed["KJI"],
                "imputed_KJI_median": float(kji.median()),
                "imputed_KJI_p025": float(kji.quantile(0.025)),
                "imputed_KJI_p975": float(kji.quantile(0.975)),
            }
        )
        all_draws.append(draws.assign(corpus=name))
    draws_long = pd.concat(all_draws, ignore_index=True) if all_draws else pd.DataFrame()
    if not draws_long.empty:
        draws_long = draws_long[["corpus", "draw", *METRICS]]
    return pd.DataFrame(summaries), draws_long


def ranking_stability_under_imputation(
    summary: pd.DataFrame, draws: pd.DataFrame, *, metric: str = "KJI"
) -> Tuple[float, pd.DataFrame]:
    """Share of draws whose ranking differs from the observed ranking, and per pair.

    The reference is the observed (exclusion) ranking. Returns
    (share_of_draws_with_any_reversal, per-pair table).
    """
    reference = dict(zip(summary["corpus"], summary[f"observed_{metric}"]))
    names = ranking(reference)
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    wide = draws.pivot(index="draw", columns="corpus", values=metric)
    n_draws = len(wide)
    changed = 0
    pair_counts = {pair: 0 for pair in pairs}
    for _, row in wide.iterrows():
        rev = reversed_pairs(row.to_dict(), reference)
        changed += bool(rev)
        for pair in rev:
            pair_counts[pair] += 1
    pair_table = pd.DataFrame(
        [
            {
                "corpus_higher_observed": a,
                "corpus_lower_observed": b,
                "observed_difference": float(reference[a]) - float(reference[b]),
                "observed_tie": _pair_sign(reference, a, b) == 0,
                "share_of_draws_reversed": (pair_counts[(a, b)] / n_draws) if n_draws else np.nan,
            }
            for a, b in pairs
        ]
    )
    share = changed / n_draws if n_draws else float("nan")
    return float(share), pair_table

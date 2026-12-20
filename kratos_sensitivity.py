"""Exploratory sensitivity analyses for KRATOS (Phase 2, see docs/analysis_plan.md).

This module adds NEW functions only. Every metric is computed by the existing
``kratos_core`` / ``kratos_diagnostics`` functions; nothing here redefines H'D,
H'C, KCDI, P or KJI. The analyses describe how the published diagnostics depend
on analyst choices (lambda, treatment of unresolved metadata, citation weighting);
they are not confidence intervals and not rankings of epistemic justice. Gender
is a metadata-derived proxy, not self-identified gender.
"""

from __future__ import annotations

from typing import Dict, Iterator, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from kratos_core import _weighted_geometric_kcdi, compute_kratos_fixed_g
from kratos_diagnostics import publication_year_normalised_weights

# Fixed by docs/analysis_plan.md (2026-12-20).
LAMBDA_GRID: Tuple[float, ...] = tuple(round(i / 10, 1) for i in range(11))
PRIMARY_LAMBDA = 0.5
IMPUTATION_B = 1000
SENSITIVITY_SEED = 20260831
TIE_TOLERANCE = 1e-9

# An int seed or a numpy SeedSequence (child stream); np.random.default_rng takes both.
SeedLike = Union[int, np.random.SeedSequence]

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
    seed: SeedLike,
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
# Independent per-corpus random streams (plan amendment 2026-12-20)
# ---------------------------------------------------------------------------


def corpus_seed_sequences(
    names: Sequence[str], master_seed: int = SENSITIVITY_SEED
) -> Dict[str, np.random.SeedSequence]:
    """Child seeds ``SeedSequence(master_seed).spawn(k)`` by alphabetical corpus name.

    The assignment depends only on the set of names, not on the upload order, and
    the children are statistically independent streams.
    """
    ordered = sorted(str(name) for name in names)
    if len(set(ordered)) != len(ordered):
        raise ValueError("corpus names must be unique")
    children = np.random.SeedSequence(int(master_seed)).spawn(len(ordered))
    return dict(zip(ordered, children))


def seed_record(seed: SeedLike) -> Dict[str, str]:
    """Serialisable description of a seed: entropy and spawn_key."""
    if isinstance(seed, np.random.SeedSequence):
        return {"seed_entropy": str(seed.entropy), "seed_spawn_key": str(tuple(seed.spawn_key))}
    return {"seed_entropy": str(int(seed)), "seed_spawn_key": "()"}


def random_streams_table(
    names: Sequence[str], master_seed: int = SENSITIVITY_SEED
) -> pd.DataFrame:
    """One row per corpus with its child seed (for CSV export and snapshots)."""
    seeds = corpus_seed_sequences(names, master_seed)
    return pd.DataFrame(
        [
            {"corpus": name, "master_seed": int(master_seed), "stream_index": i, **seed_record(child)}
            for i, (name, child) in enumerate(seeds.items())
        ]
    )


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

    ``seed`` is the master seed. Each corpus runs ``stratified_gender_sensitivity``
    with its own independent child stream from ``corpus_seed_sequences`` (plan
    amendment 2026-12-20), so there are no common random numbers across corpora;
    draw ``d`` of every corpus is still paired by index for ranking comparisons.
    Returns (summary, draws) where ``draws`` has one row per corpus and draw with
    the METRICS columns; the summary records each corpus's child seed.
    """
    seeds = corpus_seed_sequences(list(corpora), seed)
    summaries = []
    all_draws = []
    for name, frame in corpora.items():
        child = seeds[str(name)]
        _, observed = compute_kratos_fixed_g(frame, group_col=group_col, weight_col=weight_col)
        draws, _ = stratified_gender_sensitivity(frame, B=B, seed=child, weight_col=weight_col)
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
                "master_seed": int(seed),
                **seed_record(child),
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


# ---------------------------------------------------------------------------
# 3. Specification curve (multiverse)
# ---------------------------------------------------------------------------

MULTIVERSE_LAMBDAS: Tuple[float, ...] = (0.25, 0.5, 0.75)
UNRESOLVED_OPTIONS: Tuple[str, ...] = ("exclude", "impute")
WEIGHTING_OPTIONS: Tuple[str, ...] = ("raw citations", "year-normalised")
PRIMARY_SPEC = {"lambda": PRIMARY_LAMBDA, "unresolved": "exclude", "weighting": "raw citations"}
_YEAR_WEIGHT_COL = "_weight_year_normalised"


def spec_label(lam: float, unresolved: str, weighting: str) -> str:
    return f"λ={lam:g} | {unresolved} | {weighting}"


def _weight_columns(
    frame: pd.DataFrame, *, weight_col: str, year_col: Optional[str]
) -> Tuple[pd.DataFrame, Dict[str, Optional[str]]]:
    """Attach year-normalised weights when a usable publication-year column exists.

    The complete corpus is the canonical frame D (locked ``mean`` denominator).
    """
    work = frame.copy()
    columns: Dict[str, Optional[str]] = {"raw citations": weight_col, "year-normalised": None}
    if year_col and year_col in work.columns and pd.to_numeric(work[year_col], errors="coerce").notna().any():
        work[_YEAR_WEIGHT_COL] = publication_year_normalised_weights(
            work,
            work,
            year_col=year_col,
            canonical_weight_col=weight_col,
            resolved_weight_col=weight_col,
        )
        columns["year-normalised"] = _YEAR_WEIGHT_COL
    return work, columns


def specification_curve(
    frame: pd.DataFrame,
    *,
    B: int = IMPUTATION_B,
    seed: SeedLike = SENSITIVITY_SEED,
    group_col: str = "group",
    weight_col: str = "Cited by",
    year_col: Optional[str] = "Year",
    lambdas: Sequence[float] = MULTIVERSE_LAMBDAS,
) -> pd.DataFrame:
    """KJI for every lambda x unresolved-treatment x weighting specification.

    * exclude: ``compute_kratos_fixed_g`` on the resolved G=4 set;
    * impute: the stratified gender imputation (same random numbers as
      ``stratified_gender_sensitivity`` with this seed or child stream; the same
      stream serves every lambda and weighting), reported as the median
      and 2.5-97.5% range over B draws. Within each draw, lambda variants combine
      that draw's H'D and H'C with the core KCDI function and KJI = KCDI * P, as
      in ``compute_kratos_fixed_g`` (tested to match it).

    Year-normalised specifications are marked unavailable when there is no
    publication-year column.
    """
    work, weight_columns = _weight_columns(frame, weight_col=weight_col, year_col=year_col)
    rows = []

    def add(lam, unresolved, weighting, **values):
        rows.append(
            {
                "specification": spec_label(lam, unresolved, weighting),
                "lambda": float(lam),
                "unresolved": unresolved,
                "weighting": weighting,
                "available": values.pop("available", True),
                **values,
                "is_primary": bool(
                    np.isclose(lam, PRIMARY_SPEC["lambda"])
                    and unresolved == PRIMARY_SPEC["unresolved"]
                    and weighting == PRIMARY_SPEC["weighting"]
                ),
            }
        )

    # exclude
    for weighting in WEIGHTING_OPTIONS:
        wcol = weight_columns[weighting]
        for lam in lambdas:
            if wcol is None:
                add(lam, "exclude", weighting, available=False, KJI=np.nan, KJI_p025=np.nan, KJI_p975=np.nan, KCDI=np.nan, P=np.nan)
                continue
            _, d = compute_kratos_fixed_g(work, group_col=group_col, weight_col=wcol, lambda_param=float(lam))
            add(lam, "exclude", weighting, KJI=d["KJI"], KJI_p025=d["KJI"], KJI_p975=d["KJI"], KCDI=d["KCDI"], P=d["P"])

    # impute (common random numbers across lambda and weighting)
    available = {w: c for w, c in weight_columns.items() if c is not None}
    draws: Dict[Tuple[str, float], list] = {(w, float(lam)): [] for w in available for lam in lambdas}
    draws_kcdi: Dict[Tuple[str, float], list] = {key: [] for key in draws}
    draws_p: Dict[str, list] = {w: [] for w in available}
    rng = np.random.default_rng(seed)
    probabilities = _stratified_gender_probabilities(work)
    for _, gender in _iter_imputed_gender(work, probabilities, B, rng):
        imputed = work.assign(group_sensitivity=gender.astype(str) + " x " + work["region"].astype(str))
        for weighting, wcol in available.items():
            _, d = compute_kratos_fixed_g(imputed, group_col="group_sensitivity", weight_col=wcol)
            draws_p[weighting].append(d["P"])
            for lam in lambdas:
                kcdi = _weighted_geometric_kcdi(d["H_D_prime"], d["H_C_prime"], float(lam)) if d["n_docs"] > 0 else 0.0
                draws_kcdi[(weighting, float(lam))].append(kcdi)
                draws[(weighting, float(lam))].append(kcdi * d["P"])
    for weighting in WEIGHTING_OPTIONS:
        for lam in lambdas:
            key = (weighting, float(lam))
            if key not in draws:
                add(lam, "impute", weighting, available=False, KJI=np.nan, KJI_p025=np.nan, KJI_p975=np.nan, KCDI=np.nan, P=np.nan)
                continue
            kji = np.asarray(draws[key], dtype=float)
            add(
                lam, "impute", weighting,
                KJI=float(np.median(kji)),
                KJI_p025=float(np.quantile(kji, 0.025)),
                KJI_p975=float(np.quantile(kji, 0.975)),
                KCDI=float(np.median(draws_kcdi[key])),
                P=float(np.median(draws_p[weighting])),
            )
    out = pd.DataFrame(rows)
    out.insert(0, "B", int(B))
    record = seed_record(seed)
    out.insert(1, "seed_entropy", record["seed_entropy"])
    out.insert(2, "seed_spawn_key", record["seed_spawn_key"])
    return out


def multiverse_ranking(spec_tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Cross-corpus KJI ranking per specification and reversals versus primary."""
    long = pd.concat([t.assign(corpus=name) for name, t in spec_tables.items()], ignore_index=True)
    long = long[long["available"]]
    primary_rows = long[long["is_primary"]]
    primary = dict(zip(primary_rows["corpus"], primary_rows["KJI"]))
    rows = []
    for spec, sub in long.groupby("specification", sort=False):
        values = dict(zip(sub["corpus"], sub["KJI"]))
        if set(values) != set(primary):
            continue
        rev = reversed_pairs(values, primary)
        rows.append(
            {
                "specification": spec,
                "lambda": float(sub["lambda"].iloc[0]),
                "unresolved": sub["unresolved"].iloc[0],
                "weighting": sub["weighting"].iloc[0],
                "ranking": ranking_label(values),
                "same_as_primary": not rev,
                "reversals_vs_primary": _pairs_text(rev),
                "is_primary": bool(sub["is_primary"].iloc[0]),
            }
        )
    return pd.DataFrame(rows)


def ordering_stability(
    lambda_ranks: pd.DataFrame,
    imputation_share_changed: float,
    multiverse_ranks: pd.DataFrame,
    *,
    lambda_range: Tuple[float, float] = (0.25, 0.75),
    imputation_threshold: float = 0.95,
) -> Dict[str, object]:
    """Apply the planned definition of a stable cross-corpus ordering.

    Stable only if (1) the ranking equals the primary ranking for every grid lambda
    in ``lambda_range``; (2) it equals the observed ranking in at least
    ``imputation_threshold`` of the imputed draws; (3) it equals the primary
    ranking in every available multiverse specification.
    """
    lo, hi = lambda_range
    in_range = lambda_ranks[(lambda_ranks["lambda"] >= lo - 1e-12) & (lambda_ranks["lambda"] <= hi + 1e-12)]
    lambda_fail = in_range.loc[~in_range["same_as_primary"], "lambda"].tolist()
    lambda_outside = lambda_ranks.loc[
        ~lambda_ranks["same_as_primary"] & ~lambda_ranks["lambda"].isin(in_range["lambda"]), "lambda"
    ].tolist()
    imputation_ok = (1.0 - imputation_share_changed) >= imputation_threshold
    multiverse_fail = multiverse_ranks.loc[~multiverse_ranks["same_as_primary"], "specification"].tolist()
    checks = {
        "lambda_stable": not lambda_fail,
        "imputation_stable": bool(imputation_ok),
        "multiverse_stable": not multiverse_fail,
    }
    return {
        "stable": all(checks.values()),
        **checks,
        "lambda_values_changing_ranking": lambda_fail,
        "lambda_values_changing_ranking_outside_range": lambda_outside,
        "imputation_share_ranking_preserved": 1.0 - imputation_share_changed,
        "multiverse_specifications_changing_ranking": multiverse_fail,
    }


# ---------------------------------------------------------------------------
# Orchestration for the Streamlit page (aggregated outputs only).
# ---------------------------------------------------------------------------


def run_sensitivity(
    corpora: Mapping[str, pd.DataFrame],
    *,
    B: int = IMPUTATION_B,
    seed: int = SENSITIVITY_SEED,
    group_col: str = "group",
    weight_col: str = "Cited by",
    year_col: Optional[str] = "Year",
) -> Dict[str, object]:
    """Run the three planned analyses and return aggregated tables (no records)."""
    lam = lambda_sensitivity(corpora, group_col=group_col, weight_col=weight_col)
    lam_ranks = ranking_by_lambda(lam)
    imp_summary, imp_draws = imputation_sensitivity(
        corpora, B=B, seed=seed, group_col=group_col, weight_col=weight_col
    )
    share_changed, pair_table = ranking_stability_under_imputation(imp_summary, imp_draws)
    seeds = corpus_seed_sequences(list(corpora), seed)
    specs = {
        name: specification_curve(
            frame, B=B, seed=seeds[str(name)], group_col=group_col, weight_col=weight_col, year_col=year_col
        )
        for name, frame in corpora.items()
    }
    spec_long = pd.concat([t.assign(corpus=name) for name, t in specs.items()], ignore_index=True)
    multi_ranks = multiverse_ranking(specs)
    stability = (
        ordering_stability(lam_ranks, share_changed, multi_ranks) if len(corpora) > 1 else None
    )
    return {
        "random_streams": random_streams_table(list(corpora), seed),
        "lambda": lam,
        "lambda_ranking": lam_ranks,
        "imputation_summary": imp_summary,
        "imputation_draws": imp_draws,
        "imputation_share_ranking_changed": share_changed,
        "imputation_pairs": pair_table,
        "specifications": specs,
        "specification_curve": spec_long,
        "multiverse_ranking": multi_ranks,
        "stability": stability,
    }

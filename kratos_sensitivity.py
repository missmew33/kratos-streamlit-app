"""Exploratory sensitivity analyses for KRATOS (Phase 2, see docs/analysis_plan.md).

This module adds NEW functions only. Every metric is computed by the existing
``kratos_core`` / ``kratos_diagnostics`` functions; nothing here redefines H'D,
H'C, KCDI, P or KJI. The analyses describe how the published diagnostics depend
on analyst choices (lambda, treatment of unresolved metadata, citation weighting);
they are not confidence intervals and not rankings of epistemic justice. Gender
is a metadata-derived proxy, not self-identified gender.

Post hoc additions (amendment 2026-12-20b): 3-year windows for sparse publication
years, a bootstrap of the primary specification and Manski-type outer bounds for
unresolved gender. For the bounds' grid search only, ``_kji_from_cells`` evaluates
the core KJI formula on aggregate cell totals in vectorised form; it is tested to
equal ``compute_kratos_fixed_g``.
"""

from __future__ import annotations

from typing import Dict, Iterator, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from kratos_core import ALL_GROUPS, G, _weighted_geometric_kcdi, compute_kratos_fixed_g
from kratos_diagnostics import bootstrap_observed, kratos_components, publication_year_normalised_weights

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
# Post hoc (amendment 2026-12-20b): sparse years pooled in centred 3-year windows.
WINDOW_WEIGHTING = "year-normalised, 3-yr windows (post hoc)"
POST_HOC_WEIGHTINGS: Tuple[str, ...] = (WINDOW_WEIGHTING,)
WINDOW_MIN_DOCS = 5
_WINDOW_WEIGHT_COL = "_weight_year_window_normalised"
PRIMARY_SPEC = {"lambda": PRIMARY_LAMBDA, "unresolved": "exclude", "weighting": "raw citations"}
_YEAR_WEIGHT_COL = "_weight_year_normalised"


def spec_label(lam: float, unresolved: str, weighting: str) -> str:
    return f"λ={lam:g} | {unresolved} | {weighting}"


def publication_year_window_weights(
    canonical_df: pd.DataFrame,
    resolved_df: pd.DataFrame,
    *,
    year_col: str = "Year",
    canonical_weight_col: str = "Cited by",
    resolved_weight_col: str = "Cited by",
    min_docs: int = WINDOW_MIN_DOCS,
) -> np.ndarray:
    """Year-normalised weights with centred 3-year windows for sparse years (post hoc).

    As ``publication_year_normalised_weights`` (mean denominator from the complete
    corpus D), except that a year with fewer than ``min_docs`` documents in D uses the
    mean raw citation count of D in (year - 1, year, year + 1). No further widening.
    Missing years and zero denominators give weight 0.
    """
    for frame, column in (
        (canonical_df, year_col),
        (canonical_df, canonical_weight_col),
        (resolved_df, year_col),
        (resolved_df, resolved_weight_col),
    ):
        if column not in frame.columns:
            raise ValueError(f"Missing column: {column}")
    years = pd.to_numeric(canonical_df[year_col], errors="coerce")
    raw = pd.to_numeric(canonical_df[canonical_weight_col], errors="coerce").fillna(0.0).clip(lower=0.0)
    d = pd.DataFrame({"year": years, "weight": raw}).dropna(subset=["year"])
    grouped = d.groupby("year")["weight"]
    counts = grouped.size()
    denominators = grouped.mean()
    for year in counts.index[counts < min_docs]:
        window = d.loc[(d["year"] >= year - 1) & (d["year"] <= year + 1), "weight"]
        denominators.loc[year] = float(window.mean())

    resolved_year = pd.to_numeric(resolved_df[year_col], errors="coerce")
    resolved_weight = pd.to_numeric(resolved_df[resolved_weight_col], errors="coerce").fillna(0.0).clip(lower=0.0)
    out = []
    for year, weight in zip(resolved_year, resolved_weight):
        den = denominators.get(year, np.nan)
        out.append(float(weight / den) if pd.notna(den) and den > 0 else 0.0)
    return np.asarray(out, dtype=float)


def sparse_years(frame: pd.DataFrame, *, year_col: str = "Year", min_docs: int = WINDOW_MIN_DOCS) -> list:
    """Publication years with fewer than ``min_docs`` documents in the complete corpus."""
    if not year_col or year_col not in frame.columns:
        return []
    counts = pd.to_numeric(frame[year_col], errors="coerce").dropna().value_counts()
    return sorted(int(y) for y in counts.index[counts < min_docs])


def sparse_year_table(
    corpora: Mapping[str, pd.DataFrame], *, year_col: Optional[str] = "Year", min_docs: int = WINDOW_MIN_DOCS
) -> pd.DataFrame:
    """Per corpus: sparse years, and those still sparse inside their 3-year window.

    A year is "sparse after windowing" when its centred window (year - 1, year,
    year + 1) still holds fewer than ``min_docs`` documents of the complete corpus.
    """
    rows = []
    for name, frame in corpora.items():
        years = (
            pd.to_numeric(frame[year_col], errors="coerce").dropna()
            if year_col and year_col in frame.columns
            else pd.Series(dtype=float)
        )
        sparse = sparse_years(frame, year_col=year_col, min_docs=min_docs) if len(years) else []
        after = [y for y in sparse if int(((years >= y - 1) & (years <= y + 1)).sum()) < min_docs]
        rows.append(
            {
                "corpus": name,
                "n_sparse_years": len(sparse),
                "sparse_years": ", ".join(map(str, sparse)),
                "n_sparse_after_windowing": len(after),
                "sparse_after_windowing": ", ".join(map(str, after)),
            }
        )
    return pd.DataFrame(rows)


def _weight_columns(
    frame: pd.DataFrame, *, weight_col: str, year_col: Optional[str], windows: bool = False
) -> Tuple[pd.DataFrame, Dict[str, Optional[str]]]:
    """Attach year-normalised weights when a usable publication-year column exists.

    The complete corpus is the canonical frame D (locked ``mean`` denominator).
    With ``windows`` the post hoc 3-year-window weights are attached as well.
    """
    work = frame.copy()
    columns: Dict[str, Optional[str]] = {"raw citations": weight_col, "year-normalised": None}
    if windows:
        columns[WINDOW_WEIGHTING] = None
    if year_col and year_col in work.columns and pd.to_numeric(work[year_col], errors="coerce").notna().any():
        work[_YEAR_WEIGHT_COL] = publication_year_normalised_weights(
            work,
            work,
            year_col=year_col,
            canonical_weight_col=weight_col,
            resolved_weight_col=weight_col,
        )
        columns["year-normalised"] = _YEAR_WEIGHT_COL
        if windows:
            work[_WINDOW_WEIGHT_COL] = publication_year_window_weights(
                work, work, year_col=year_col, canonical_weight_col=weight_col, resolved_weight_col=weight_col
            )
            columns[WINDOW_WEIGHTING] = _WINDOW_WEIGHT_COL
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
    post_hoc: bool = False,
) -> pd.DataFrame:
    """KJI for every lambda x unresolved-treatment x weighting specification.

    With ``post_hoc`` the 3-year-window weighting (amendment 2026-12-20b) is added
    and every row carries a ``post_hoc`` flag; the default output is unchanged.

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
    work, weight_columns = _weight_columns(frame, weight_col=weight_col, year_col=year_col, windows=post_hoc)
    weightings = WEIGHTING_OPTIONS + (POST_HOC_WEIGHTINGS if post_hoc else ())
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
                **({"post_hoc": weighting in POST_HOC_WEIGHTINGS} if post_hoc else {}),
                "is_primary": bool(
                    np.isclose(lam, PRIMARY_SPEC["lambda"])
                    and unresolved == PRIMARY_SPEC["unresolved"]
                    and weighting == PRIMARY_SPEC["weighting"]
                ),
            }
        )

    # exclude
    for weighting in weightings:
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
    for weighting in weightings:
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
                **({"post_hoc": bool(sub["post_hoc"].iloc[0])} if "post_hoc" in sub.columns else {}),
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
# Post hoc (amendment 2026-12-20b): bootstrap of the primary specification
# ---------------------------------------------------------------------------

BOOTSTRAP_B = 2000


def corpus_bootstrap_seed_sequences(
    names: Sequence[str], master_seed: int = SENSITIVITY_SEED
) -> Dict[str, np.random.SeedSequence]:
    """First grandchild of each corpus child stream: SeedSequence(master, spawn_key=(i, 0)).

    Independent of the imputation stream (spawn_key (i,)) and of upload order.
    """
    children = corpus_seed_sequences(names, master_seed)
    return {
        name: np.random.SeedSequence(int(master_seed), spawn_key=tuple(child.spawn_key) + (0,))
        for name, child in children.items()
    }


def bootstrap_primary(
    corpora: Mapping[str, pd.DataFrame],
    *,
    B: int = BOOTSTRAP_B,
    seed: int = SENSITIVITY_SEED,
    group_col: str = "group",
    weight_col: str = "Cited by",
    lam: float = PRIMARY_LAMBDA,
) -> pd.DataFrame:
    """Percentile 95% bootstrap interval of the primary KJI (``bootstrap_observed``).

    Resamples documents of the resolved G=4 set (composition allowed to vary),
    raw citations, lambda = 0.5. One row per corpus, with the grandchild seed.
    """
    seeds = corpus_bootstrap_seed_sequences(list(corpora), seed)
    codes = {group: i for i, group in enumerate(ALL_GROUPS)}
    rows = []
    for name, frame in corpora.items():
        resolved = frame[frame[group_col].isin(ALL_GROUPS)]
        groups = resolved[group_col].map(codes).to_numpy(dtype=int)
        cites = pd.to_numeric(resolved[weight_col], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy()
        child = seeds[str(name)]
        result = bootstrap_observed(groups, cites, B=B, lam=lam, seed=child, stats=("KCDI", "P", "KJI"))
        kji = result["KJI"]
        rows.append(
            {
                "corpus": name,
                "B": int(B),
                "lambda": float(lam),
                "master_seed": int(seed),
                **seed_record(child),
                "n_resolved": int(len(resolved)),
                "observed_KJI": kji["observed"],
                "boot_median_KJI": kji["boot_median"],
                "ci95_low_KJI": kji["boot_q025"],
                "ci95_high_KJI": kji["boot_q975"],
            }
        )
    return pd.DataFrame(rows)


def _resolved_codes(frame: pd.DataFrame, group_col: str, weight_col: str):
    resolved = frame[frame[group_col].isin(ALL_GROUPS)]
    groups = resolved[group_col].map({group: i for i, group in enumerate(ALL_GROUPS)}).to_numpy(dtype=int)
    cites = pd.to_numeric(resolved[weight_col], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy()
    return groups, cites


def bootstrap_kji_draws(groups, cites, *, B: int, seed: SeedLike, lam: float = PRIMARY_LAMBDA) -> np.ndarray:
    """Per-draw KJI replaying exactly the random sequence of ``bootstrap_observed``.

    Same generator, same ``rng.integers(0, n, n)`` calls and same ``kratos_components``,
    so its percentiles equal ``bootstrap_observed``'s (tested).
    """
    if B <= 0:
        raise ValueError("B must be positive")
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups, dtype=int)
    cites = np.asarray(cites, dtype=float)
    n = len(groups)
    out = np.empty(B, dtype=float)
    for b in range(B):
        idx = rng.integers(0, n, n)
        out[b] = kratos_components(groups[idx], cites[idx], lam)["KJI"]
    return out


def bootstrap_pairwise(
    corpora: Mapping[str, pd.DataFrame],
    *,
    B: int = BOOTSTRAP_B,
    seed: int = SENSITIVITY_SEED,
    group_col: str = "group",
    weight_col: str = "Cited by",
    lam: float = PRIMARY_LAMBDA,
    tol: float = TIE_TOLERANCE,
) -> pd.DataFrame:
    """For each pair of corpora: share of draws keeping the reference order and 95% CI of the difference.

    Reference order = observed primary KJI (higher corpus first). Draws are paired by
    index; corpus samples are independent (separate grandchild seeds).
    """
    seeds = corpus_bootstrap_seed_sequences(list(corpora), seed)
    draws, observed = {}, {}
    for name, frame in corpora.items():
        groups, cites = _resolved_codes(frame, group_col, weight_col)
        draws[name] = bootstrap_kji_draws(groups, cites, B=B, seed=seeds[str(name)], lam=lam)
        observed[name] = kratos_components(groups, cites, lam)["KJI"]
    rows = []
    names = list(corpora)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            hi, lo = (a, b) if observed[a] >= observed[b] else (b, a)
            diff = draws[hi] - draws[lo]
            rows.append(
                {
                    "corpus_higher_observed": hi,
                    "corpus_lower_observed": lo,
                    "B": int(B),
                    "observed_difference": observed[hi] - observed[lo],
                    "observed_tie": bool(abs(observed[hi] - observed[lo]) < tol),
                    "share_draws_order_maintained": float(np.mean(diff >= tol)),
                    "ci95_low_difference": float(np.quantile(diff, 0.025)),
                    "ci95_high_difference": float(np.quantile(diff, 0.975)),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Post hoc (amendment 2026-12-20b): Manski-type outer bounds for unresolved gender
# ---------------------------------------------------------------------------

_REGIONS: Tuple[str, ...] = ("Global North", "Global South")
# Cell order used by the vectorised evaluator: (female, GN), (male, GN), (female, GS), (male, GS).
_CELL_ORDER: Tuple[str, ...] = tuple(f"{g} x {r}" for r in _REGIONS for g in ("female", "male"))
BOUNDS_T_GRID = 9
BOUNDS_N_STARTS = 8
BOUNDS_MAX_K_PAIRS = 250_000


def _entropy_rows(shares: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(shares > 0, -shares * np.log(np.where(shares > 0, shares, 1.0)), 0.0)
    return terms.sum(axis=-1) / np.log(G)


def _kji_from_cells(n: np.ndarray, c: np.ndarray, lam: float = PRIMARY_LAMBDA) -> np.ndarray:
    """KJI from cell document counts ``n`` and citation totals ``c`` (last axis = 4 cells).

    Same formula as ``compute_kratos_fixed_g`` (tested to match it): p = n/N,
    s = c/C, H'D and H'C normalised entropies, KCDI = H'D^lam H'C^(1-lam),
    A = max(0, 1-|p-1/G|/(1/G)), S = max(0, 1-|s/p-1|) (0 if p = 0), KJI = KCDI*mean(A*S).
    """
    n = np.asarray(n, dtype=float)
    c = np.asarray(c, dtype=float)
    N = n.sum(axis=-1, keepdims=True)
    C = c.sum(axis=-1, keepdims=True)
    p = np.divide(n, N, out=np.zeros_like(n), where=N > 0)
    s = np.divide(c, C, out=np.zeros_like(c), where=C > 0)
    hd, hc = _entropy_rows(p), _entropy_rows(s)
    if lam == 0.0:
        kcdi = hc
    elif lam == 1.0:
        kcdi = hd
    else:
        kcdi = hd ** lam * hc ** (1.0 - lam)
    kcdi = np.where(N[..., 0] > 0, kcdi, 0.0)
    a = np.maximum(0.0, 1.0 - np.abs(p - 1.0 / G) * G)
    ratio = np.divide(s, p, out=np.zeros_like(s), where=p > 0)
    recog = np.where(p > 0, np.maximum(0.0, 1.0 - np.abs(ratio - 1.0)), 0.0)
    return kcdi * (a * recog).mean(axis=-1)


def _bounds_inputs(frame: pd.DataFrame, weight_col: str):
    """Resolved cell totals and, per region, the citations of unresolved-gender records.

    Built from ``gender_category`` and ``region`` exactly as the imputation does.
    """
    weights = pd.to_numeric(frame[weight_col], errors="coerce").fillna(0.0).clip(lower=0.0)
    gender, region = frame["gender_category"], frame["region"]
    n0 = np.zeros(4)
    c0 = np.zeros(4)
    for j, cell in enumerate(_CELL_ORDER):
        g, r = cell.split(" x ")
        mask = (gender == g) & (region == r)
        n0[j] = float(mask.sum())
        c0[j] = float(weights[mask].sum())
    unknown = {r: np.sort(weights[(region == r) & (gender == "unknown")].to_numpy(dtype=float)) for r in _REGIONS}
    return n0, c0, unknown


class _Envelope:
    """Feasible (k, c) for one region: c in [sum of k least cited, sum of k most cited]."""

    def __init__(self, citations: np.ndarray):
        w = np.sort(np.asarray(citations, dtype=float))
        self.m = int(w.size)
        self.total = float(w.sum())
        self.low = np.concatenate([[0.0], np.cumsum(w)])
        self.high = np.concatenate([[0.0], np.cumsum(w[::-1])])

    def c(self, k, t):
        k = np.asarray(k, dtype=int)
        return self.low[k] + np.asarray(t, dtype=float) * (self.high[k] - self.low[k])


def _cells(n0, c0, env_gn: _Envelope, env_gs: _Envelope, k_gn, t_gn, k_gs, t_gs):
    k_gn, t_gn, k_gs, t_gs = np.broadcast_arrays(
        np.asarray(k_gn), np.asarray(t_gn, dtype=float), np.asarray(k_gs), np.asarray(t_gs, dtype=float)
    )
    c_gn = env_gn.c(k_gn, t_gn)
    c_gs = env_gs.c(k_gs, t_gs)
    n = np.stack(
        [n0[0] + k_gn, n0[1] + env_gn.m - k_gn, n0[2] + k_gs, n0[3] + env_gs.m - k_gs], axis=-1
    ).astype(float)
    c = np.stack(
        [c0[0] + c_gn, c0[1] + env_gn.total - c_gn, c0[2] + c_gs, c0[3] + env_gs.total - c_gs], axis=-1
    )
    return n, c, c_gn, c_gs


def _optimise_bounds(n0, c0, env_gn, env_gs, lam, t_grid, n_starts, max_k_pairs):
    """Global grid over k in both regions x t grid, then pattern search from the best points."""
    ks_gn = np.arange(env_gn.m + 1)
    ks_gs = np.arange(env_gs.m + 1)
    if ks_gn.size * ks_gs.size > max_k_pairs:
        step = int(np.ceil(np.sqrt(ks_gn.size * ks_gs.size / max_k_pairs)))
        ks_gn = np.unique(np.concatenate([ks_gn[::step], [env_gn.m]]))
        ks_gs = np.unique(np.concatenate([ks_gs[::step], [env_gs.m]]))
    ts = np.linspace(0.0, 1.0, t_grid)
    best = {"min": [], "max": []}
    KG, TG, TS = np.meshgrid(ks_gs, ts, ts, indexing="ij")
    for k_gn in ks_gn:
        n, c, _, _ = _cells(n0, c0, env_gn, env_gs, k_gn, TG, KG, TS)
        val = _kji_from_cells(n, c, lam).ravel()
        order = np.argsort(val)
        for kind, idx in (("min", order[:n_starts]), ("max", order[::-1][:n_starts])):
            for i in idx:
                best[kind].append((float(val[i]), (int(k_gn), float(TG.ravel()[i]), int(KG.ravel()[i]), float(TS.ravel()[i]))))
    corners = [(kg, 0.0, ks, 0.0) for kg in (0, env_gn.m) for ks in (0, env_gs.m)]

    def evaluate(x):
        n, c, _, _ = _cells(n0, c0, env_gn, env_gs, x[0], x[1], x[2], x[3])
        return float(_kji_from_cells(n, c, lam))

    def refine(x, sign):
        x = list(x)
        fx = evaluate(x)
        step_k = [max(1, env_gn.m // 20), max(1, env_gs.m // 20)]
        step_t = [0.125, 0.125]
        for _ in range(2000):
            improved = False
            for dim, (lo, hi, is_k, which) in enumerate(
                [(0, env_gn.m, True, 0), (0.0, 1.0, False, 0), (0, env_gs.m, True, 1), (0.0, 1.0, False, 1)]
            ):
                step = step_k[which] if is_k else step_t[which]
                for direction in (-1, 1):
                    y = list(x)
                    y[dim] = min(hi, max(lo, y[dim] + direction * step))
                    fy = evaluate(y)
                    if sign * fy > sign * fx + 1e-15:
                        x, fx, improved = y, fy, True
            if not improved:
                if all(s == 1 for s in step_k) and max(step_t) < 1e-7:
                    break
                step_k = [max(1, s // 2) for s in step_k]
                step_t = [s / 2 for s in step_t]
        return fx, x

    results = {}
    for kind, sign in (("min", -1.0), ("max", 1.0)):
        cands = sorted(best[kind], key=lambda v: sign * v[0], reverse=True)
        starts, seen = [], set()
        for _, x in cands:
            key = (x[0], x[2])
            if key not in seen:
                seen.add(key)
                starts.append(x)
            if len(starts) >= n_starts:
                break
        outcomes = [refine(x, sign) for x in starts + corners]
        results[kind] = max(outcomes, key=lambda o: sign * o[0])
    return results


def unresolved_gender_bounds(
    corpora: Mapping[str, pd.DataFrame],
    *,
    imputation_summary: Optional[pd.DataFrame] = None,
    group_col: str = "group",
    weight_col: str = "Cited by",
    lam: float = PRIMARY_LAMBDA,
    t_grid: int = BOUNDS_T_GRID,
    n_starts: int = BOUNDS_N_STARTS,
    max_k_pairs: int = BOUNDS_MAX_K_PAIRS,
) -> pd.DataFrame:
    """Manski-type outer bounds of KJI over all assignments of unresolved gender.

    Only records with unresolved gender and known GN/GS region are assigned (as in
    the imputation). The bounds optimise over the continuous relaxation of each
    region's (k, citations) envelope, so they are an OUTER bound. The 4 region-level
    corners (each region all female or all male) are reported for comparison with
    the manuscript. ``observed_KJI_resolved_set`` is a different estimand (resolved
    records only) and is not expected to lie within the bounds.
    """
    imp = imputation_summary.set_index("corpus") if imputation_summary is not None else None
    rows = []
    for name, frame in corpora.items():
        n0, c0, unknown = _bounds_inputs(frame, weight_col)
        env_gn, env_gs = _Envelope(unknown["Global North"]), _Envelope(unknown["Global South"])
        res = _optimise_bounds(n0, c0, env_gn, env_gs, lam, t_grid, n_starts, max_k_pairs)
        _, observed = compute_kratos_fixed_g(frame, group_col=group_col, weight_col=weight_col, lambda_param=lam)
        row = {
            "corpus": name,
            "lambda": float(lam),
            "bound_type": "outer (continuous relaxation)",
            "n_unresolved_gender_GN": env_gn.m,
            "n_unresolved_gender_GS": env_gs.m,
            "KJI_lower": res["min"][0],
            "KJI_upper": res["max"][0],
        }
        for kind in ("min", "max"):
            x = res[kind][1]
            _, _, c_gn, c_gs = _cells(n0, c0, env_gn, env_gs, x[0], x[1], x[2], x[3])
            row.update(
                {
                    f"arg{kind}_k_female_GN": int(x[0]),
                    f"arg{kind}_citations_female_GN": float(c_gn),
                    f"arg{kind}_k_female_GS": int(x[2]),
                    f"arg{kind}_citations_female_GS": float(c_gs),
                }
            )
        for gn in ("female", "male"):
            for gs in ("female", "male"):
                work = frame.copy()
                gender = work["gender_category"].copy()
                gender[(work["region"] == "Global North") & (gender == "unknown")] = gn
                gender[(work["region"] == "Global South") & (gender == "unknown")] = gs
                work["group_corner"] = gender.astype(str) + " x " + work["region"].astype(str)
                _, d = compute_kratos_fixed_g(work, group_col="group_corner", weight_col=weight_col, lambda_param=lam)
                row[f"corner_KJI_GN_{gn}_GS_{gs}"] = d["KJI"]
        row["observed_KJI_resolved_set"] = observed["KJI"]
        if imp is not None and name in imp.index:
            row["imputed_KJI_median"] = float(imp.loc[name, "imputed_KJI_median"])
        rows.append(row)
    return pd.DataFrame(rows)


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
    post_hoc: bool = False,
    bootstrap_B: int = BOOTSTRAP_B,
) -> Dict[str, object]:
    """Run the three planned analyses and return aggregated tables (no records).

    With ``post_hoc`` (amendment 2026-12-20b) it also adds the 3-year-window
    specifications (flagged, excluded from the planned verdict), the bootstrap of
    the primary specification and the Manski-type bounds.
    """
    lam = lambda_sensitivity(corpora, group_col=group_col, weight_col=weight_col)
    lam_ranks = ranking_by_lambda(lam)
    imp_summary, imp_draws = imputation_sensitivity(
        corpora, B=B, seed=seed, group_col=group_col, weight_col=weight_col
    )
    share_changed, pair_table = ranking_stability_under_imputation(imp_summary, imp_draws)
    seeds = corpus_seed_sequences(list(corpora), seed)
    specs = {
        name: specification_curve(
            frame, B=B, seed=seeds[str(name)], group_col=group_col, weight_col=weight_col, year_col=year_col,
            post_hoc=post_hoc,
        )
        for name, frame in corpora.items()
    }
    spec_long = pd.concat([t.assign(corpus=name) for name, t in specs.items()], ignore_index=True)
    multi_ranks = multiverse_ranking(specs)
    planned_ranks = multi_ranks[~multi_ranks["post_hoc"]] if "post_hoc" in multi_ranks.columns else multi_ranks
    stability = (
        ordering_stability(lam_ranks, share_changed, planned_ranks) if len(corpora) > 1 else None
    )
    extra: Dict[str, object] = {}
    if post_hoc:
        extra["bootstrap"] = bootstrap_primary(
            corpora, B=bootstrap_B, seed=seed, group_col=group_col, weight_col=weight_col
        )
        extra["bounds"] = unresolved_gender_bounds(
            corpora, imputation_summary=imp_summary, group_col=group_col, weight_col=weight_col
        )
        extra["sparse_years"] = sparse_year_table(corpora, year_col=year_col)
        if len(corpora) > 1:
            extra["bootstrap_pairs"] = bootstrap_pairwise(
                corpora, B=bootstrap_B, seed=seed, group_col=group_col, weight_col=weight_col
            )
        if len(corpora) > 1:
            post = multi_ranks[multi_ranks["post_hoc"]]
            extra["post_hoc_multiverse_specifications_changing_ranking"] = post.loc[
                ~post["same_as_primary"], "specification"
            ].tolist()
    return {
        **extra,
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

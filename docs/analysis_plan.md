# KRATOS analysis plan

Entries are dated and appended; earlier entries are not edited after results are seen.

---

## 2026-12-20 — Phase 2 – Sensitivity (exploratory)

**Status:** fixed before any analysis code or real-data results were produced.
**Scope:** exploratory sensitivity of the existing KRATOS metrics. No metric definition
changes: `kratos_core.py` and the existing functions of `kratos_diagnostics.py` are used
as they are; new code lives in `kratos_sensitivity.py` and only calls them.
**Interpretation:** these analyses describe how much the published diagnostics depend on
analyst choices. They are not confidence intervals, not tests of causal demographic
effects, and not rankings of epistemic justice (README, "Interpretation"). Gender is a
metadata-derived proxy, not self-identified gender.

### Fixed parameters

| Parameter | Value |
|---|---|
| λ grid (KCDI balance) | {0, 0.1, 0.2, …, 1.0} (11 values) |
| Primary λ | 0.5 (manuscript specification) |
| Imputation draws B | 1,000 per corpus (app may offer fewer for exploration; reported results use 1,000) |
| Random seed | 20260831 |
| Ranking metric | KJI (KCDI also shown in the λ figure) |
| Tie tolerance | \|ΔKJI\| < 1e-9 is a tie, never counted as a reversal |

### 1. λ sensitivity

KCDI and KJI are computed with `compute_kratos_fixed_g` for every λ in the grid and every
corpus, on the primary G=4 resolved set with raw citation weights. For each λ the corpora
are ranked by KJI (descending). A *reversal* is a pair of corpora whose order differs from
the order at the previous grid value; a *change versus primary* is any λ whose full ranking
differs from the ranking at λ = 0.5.

### 2. Unresolved metadata (imputation)

The procedure is the existing `stratified_gender_sensitivity` from
`scripts/kratos_g4_sensitivity.py`, moved unchanged into `kratos_sensitivity.py`:
unresolved gender is imputed only for records with known Global North/South geography,
drawing female/male with the observed resolved-gender share of that region in the same
corpus; geography-unknown records stay excluded. `matched_size_sensitivity` moves with it.
A regression test checks that the moved functions reproduce the original outputs exactly.

Reported per corpus: observed KJI (exclusion), and the median and 2.5–97.5% range of KJI
over the B imputed draws (λ = 0.5, raw citations). Across corpora: the share of draws whose
KJI ranking differs from the observed ranking, and the share of draws in which each pair of
corpora swaps order. Draws are paired by index across corpora (each corpus uses the same
seed, as in the original script).

### 3. Specification curve (multiverse)

12 specifications per corpus:

- λ ∈ {0.25, 0.5, 0.75}
- unresolved metadata ∈ {exclude (primary), impute (procedure 2)}
- citation weighting ∈ {raw citations (primary), publication-year-normalised}

Publication-year-normalised weights use `publication_year_normalised_weights` with the
complete corpus D as the canonical frame and the locked `mean` denominator. If a corpus has
no publication-year column, the 6 year-normalised specifications are reported as
unavailable rather than approximated.

For "impute" specifications the reported KJI is the median over the same B imputed draws
(common random numbers across λ and weighting), shown with its 2.5–97.5% range. λ variants
within a draw combine that draw's H′D and H′C with the core KCDI combination function, so
no formula is re-implemented. **Primary specification:** λ = 0.5, exclude, raw citations.

### What counts as a "stable ordering" between corpora

The reference ordering is the KJI ranking of the corpora under the primary specification.
The ordering is called **stable** only if all three hold:

1. **λ:** the ranking is identical to the reference for every λ in [0.25, 0.75] of the grid
   (reversals outside that range are reported but do not by themselves break stability);
2. **imputation:** the ranking is identical to the reference in at least 95% of the B
   imputed draws;
3. **multiverse:** the ranking is identical to the reference in all available
   specifications.

Otherwise the ordering is reported as **not stable**, listing the pairs of corpora and the
choices (λ values, imputation share, specifications) responsible. Stability is reported per
pair as well as for the full ranking. Pairs whose reference difference is a tie are
reported as ties.

### Outputs

Figures (synthetic data only in the repository gallery), aggregated CSVs (no record-level
data) and the new Streamlit page `pages/4_Sensitivity.py`. No Scopus records are added.

---

### Amendment 2026-12-20: independent per-corpus random streams

**Status:** added the same day, after review of the implementation and **before any analysis
of real data**. The original entry above is left unchanged.

**Change.** In procedure 2 (imputation) and in the "impute" specifications of procedure 3,
each corpus no longer reuses the master seed. Instead, independent child streams are derived
with `numpy.random.SeedSequence(20260831).spawn(k)`, where *k* is the number of corpora, and
child *i* is assigned to the *i*-th corpus in **alphabetical order of corpus name** (so the
assignment is reproducible and does not depend on upload order). Each corpus's child seed
(`entropy`, `spawn_key`) is recorded in the aggregated CSV outputs and in the run snapshot.

**Reason.** With one seed shared by all corpora, the imputation draws of different corpora
share common random numbers. That induces artificial correlation between corpora, which
understates how often the cross-corpus ordering changes under imputation and biases the
stability verdict towards "stable". Independent streams remove that correlation.

**Unchanged.**
- Within a corpus, the same child stream is reused for every λ and weighting of the
  specification curve, so specifications are still compared on the same imputed draws.
- Draws are still paired by index across corpora for ranking comparisons; with independent
  streams this pairing no longer induces correlation.
- The single-corpus CLI `scripts/kratos_g4_sensitivity.py` keeps using the seed it is given
  (default 20260831) and its outputs remain byte-identical to the previous version.
- B = 1,000, master seed 20260831, λ grid, specifications and the stability definition.

---

### Amendment 2026-12-20b (post hoc, after viewing real-data results)

**Status: post hoc.** This amendment was written **after** the Phase 2 analysis had been run on
the real KRATOS corpora (2026-12-20). It is not part of the pre-specified plan and its results
must be reported as post hoc. The original entry and the first amendment above are unchanged.
The original specifications and the planned stability verdict are kept and reported **alongside**
the post hoc ones; the post hoc analyses do not enter the planned verdict.

**Motivation.** On the real corpora the cross-corpus KJI ordering reversed between Climate and
Trade Fairs/MICE under publication-year-normalised weights. MICE is small (N = 101) and has
several publication years with very few documents, so year-cohort denominators may be unstable.
In addition, the plan reported imputation only as a random-draw distribution, with no
uncertainty for the primary specification and no partial-identification bounds.

**(a) Sparse publication years: 3-year windows (post hoc weighting option).**
- Counts are taken in the complete canonical corpus D (all records with a numeric year).
- A year with fewer than 5 documents uses as denominator the mean raw citation count of all D
  documents published in the centred window (year − 1, year, year + 1). Every other year keeps
  its own one-year mean, as in `publication_year_normalised_weights`. A window that still holds
  fewer than 5 documents is used as is (no further widening). Missing years and zero denominators
  give weight 0, as in the original function.
- New weighting option "year-normalised, 3-yr windows (post hoc)", crossed with
  λ ∈ {0.25, 0.5, 0.75} × unresolved ∈ {exclude, impute}: 6 extra specifications per corpus,
  flagged `post_hoc`. With no sparse year they equal the year-normalised specifications.

**(b) Bootstrap of the primary specification.**
- `kratos_diagnostics.bootstrap_observed` (overall document bootstrap of the resolved G=4 set,
  composition allowed to vary), λ = 0.5, raw citations, B = 2,000, percentile 95% interval
  (2.5% and 97.5%).
- Seeds: for the corpus with child stream `SeedSequence(20260831).spawn(k)[i]` (alphabetical
  order, first amendment), the bootstrap uses its first grandchild,
  `SeedSequence(20260831, spawn_key=(i, 0))`, so it is reproducible and independent of the
  imputation stream. Entropy and spawn_key are recorded.

**(c) Manski-type bounds for unresolved gender.**
- Scope: the same records the imputation treats, i.e. unresolved gender with known Global
  North/South region; geography-unknown records stay excluded. Raw citations, λ = 0.5.
- Feasible set: in each region with n_u such records, the documents assigned "female" are
  described by (k, c), k = 0..n_u, where c lies between the sum of the k least-cited and the sum
  of the k most-cited records (the rest are "male"). The bounds are the minimum and maximum of KJI
  over the **continuous relaxation** of this envelope in both regions jointly. This is an
  **outer bound**: it contains every discrete assignment, but may be wider than the sharp bound.
- Optimisation: global search, not local: every k in each region (a dense grid; strided only if
  the k-grid exceeds 250,000 pairs) × a grid of 9 positions of c within each region's envelope,
  followed by local pattern-search refinement from the 8 best grid points and the 4 corners
  (multiple starts), separately for the minimum and the maximum. The argmin and argmax
  (k and citations per region) are recorded.
- Reference values comparable with the manuscript: the 4 region-level corner assignments
  (each region all "female" or all "male").
- **Distinct estimands.** The bounds refer to the KJI of the G=4 set **after** assigning the
  unresolved records; the observed KJI is computed on the **resolved set only** (unresolved
  excluded). The observed value is reported next to the bounds, labelled as a different
  estimand, and is not required to lie within them. The bounds must contain every imputed
  draw (and their median) and the 4 corners, since all of them are feasible assignments.

**Precision of (b), added 2026-12-20 16:18 CET, before the corresponding code (still post hoc).**
- Pairwise bootstrap comparison: for every pair of corpora (X, Y), with the reference order
  given by the observed primary KJI, report the share of bootstrap draws in which the order is
  maintained (KJI_X − KJI_Y has the same sign as observed; |difference| < 1e-9 counts as not
  maintained) and the percentile 95% interval of KJI_X − KJI_Y.
- Draws are paired by index; the corpus bootstrap samples are independent (separate grandchild
  seeds), so the pairing induces no correlation.
- Per-draw values are obtained by replaying exactly the random sequence of
  `bootstrap_observed` (same seed, same `rng.integers(0, n, n)` calls, same
  `kratos_components`), so the per-corpus intervals are identical to that function's output.
- Clarification of (a): per corpus, years that still hold fewer than 5 documents inside their
  3-year window are reported and flagged as "sparse after windowing"; the rule itself is unchanged.

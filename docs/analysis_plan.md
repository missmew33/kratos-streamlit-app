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

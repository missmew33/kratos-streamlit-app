# KRATOS v2.3 — Bibliometric Recognition Diagnostic

KRATOS is an auditable Python/Streamlit research instrument for examining whether bibliometric recognition signals are distributed comparably across predefined knowledge-producing positions.

The production application is `app.py`. The computational definitions live in `kratos_core.py`. Robustness and validation diagnostics live in `kratos_diagnostics.py` and are exposed interactively through `pages/2_Robustness_diagnostics.py`.

## Archived software record

The manuscript-associated KRATOS v2.3 software and reproducibility record is archived in Zenodo as Version 4:

> González-Barbado, M.-D., & Barbado González, A. (2026). *KRATOS v2.3: Software and Reproducibility Release* (Version 4) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.23267406

Concept DOI (all versions): `10.5281/zenodo.22749724`.

The archived empirical release is a frozen reproducibility snapshot tied to tag `v2.3.0` and commit `9d83386ed4b03594d69cb360c5f8ab60d73c0c4f`. Its files are under embargo until 12 December 2026; reviewer access is supplied separately through the journal submission process. The live `main` branch may contain subsequent maintenance or documentation corrections and should not be treated as byte-identical to the archived release.

## Current measurement regime

The substantive analytical universe is fixed at **G=4**:

- female × Global North
- female × Global South
- male × Global North
- male × Global South

Gender is a **metadata-derived proxy**, not self-identified gender. Unresolved gender or geography remains an `unknown` audit state and is excluded from the primary G=4 parity universe. Demographic coverage is reported explicitly.

One document is attributed to the **first author**. For raw Scopus data, geography is resolved from the first listed affiliation of that first author using conservative exact-country matching.

## KRATOS metrics

For document shares `p_u` and citation shares `s_u` over the fixed four-cell universe:

```text
H_D_prime = normalised Shannon entropy of document shares
H_C_prime = normalised Shannon entropy of citation shares
KCDI      = H_D_prime^lambda * H_C_prime^(1-lambda)
A(u)      = max(0, 1 - |p_u - 1/4| / (1/4))
S(u)      = max(0, 1 - |s_u/p_u - 1|)
P         = mean[A(u) * S(u)] over G=4
R         = 1 - P
KJI       = KCDI * P
```

The primary specification uses `lambda = 0.5`.

`KJI <= KCDI` and `KCDI - KJI = KCDI(1-P)` are architectural identities. The term *Justice* is retained only in the legacy name *KRATOS Justice Index*; KJI does not operationalise epistemic justice. These identities are **not** empirical tests of canonical closure, epistemic stigma, or epistemic injustice.

### Why `W_norm` was removed

The former range-normalised component

```text
(mean - min) / (max - min)
```

did not behave as a valid measure of citation evenness: near-equal citation totals could receive low values, more unequal configurations could receive higher values, and the equality convention introduced a discontinuity. KRATOS v2.2+ therefore uses `H_C_prime`, normalised Shannon entropy of citation shares over the same fixed G=4 universe as `H_D_prime`.

## Robustness diagnostics added in v2.3

### Resolved-set permutation null calibration

The null calibration freezes the exact resolved analytical set `D_R` and preserves:

- `N_R`;
- the four G=4 group labels and group sizes;
- the empirical citation-count distribution among resolved records.

Citation counts are then permuted across those same resolved records. This removes only the association between analytical group and citation outcome. The procedure is equivalent to permuting group labels while preserving group sizes, but makes the frozen resolved set explicit.

For `H_C_prime`, `KCDI`, `P`, and `KJI`, KRATOS reports:

- observed value;
- null median;
- empirical 2.5th and 97.5th percentiles;
- observed-minus-null-median;
- Monte Carlo corrected lower- and upper-tail probabilities;
- whether the observed value lies below, within, or above the 95% null range.

These quantities are **conditional diagnostic baselines**, not population-level confidence intervals and not evidence of causal demographic effects.

### Composition diagnostics

Two supplementary quantities are reported to make the architecture of `P` more transparent:

```text
A_bar = mean[A(u)]
P_S   = sum[p_u * S(u)]
```

`A_bar` is the maximum attainable value of `P` if `S(u)=1` for all four groups under the fixed `p*=1/4` reference. `P_S` summarises proportional recognition without using the fixed parity reference. It remains composition-weighted and is therefore a supplementary diagnostic, not a replacement for `P` or `KJI`.

## Citation concentration

Document-level citation concentration is reported separately using:

- Gini coefficient
- Herfindahl–Hirschman Index (HHI)
- Top 10% citation share

These are full-corpus descriptive diagnostics and are not components of KCDI, P, or KJI.

## Inputs

The production Streamlit application accepts CSV files with a citation-count column plus one of the following:

1. raw Scopus `Authors with affiliations` data;
2. an explicit first-author country field; or
3. precomputed KRATOS demographic audit fields (`group`, `gender_category`, `region`).

For manuscript-grade permutation calibration, use the **exact frozen record-level audit CSV** used internally to generate the primary KRATOS estimates. Record-level Scopus-derived files and record-level demographic-audit outputs are not committed to, or intended for public redistribution through, this repository.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The main app now exposes a separate **Robustness diagnostics** page automatically through Streamlit's `pages/` directory.

The compatibility entrypoint also remains valid:

```bash
streamlit run app_v2_2.py
```

## Data distribution boundary

Raw or record-level Scopus-derived metadata are not redistributed through this repository. Record-level demographic-resolution outputs may contain source metadata and inferred analytical classifications and should remain restricted to the internal reproducibility workflow. Public releases should contain code, tests, environment pins, aggregate demographic-resolution summaries, sensitivity outputs, and non-identifying fingerprints only.

## Figures and exploratory sensitivity page

**Figures (Phase 1).** `kratos_plots.py` turns existing core/diagnostic outputs into Plotly figures without recomputing any metric. The main app shows document vs citation shares by G=4 cell (with the 1/4 reference), a cross-corpus comparison of H′D, H′C, P, KCDI and KJI, demographic coverage (G=4 analytical set and excluded documents by reason) and a citation Lorenz curve with Gini and top-10% share; the robustness page adds one permutation-null histogram per metric. The four G=4 cells use a fixed colour-blind-safe palette, every figure states that gender is a metadata-derived proxy, and each figure can be downloaded as PNG or SVG (kaleido; if Chrome/Chromium is unavailable the app points to the chart toolbar's camera button instead).

**Sensitivity page (Phase 2, exploratory).** `pages/4_Sensitivity.py` implements the analyses fixed in `docs/analysis_plan.md` (entry 2026-12-20) through `kratos_sensitivity.py`, which only calls the existing functions:

- KCDI and KJI over λ ∈ {0, 0.1, …, 1}, with the cross-corpus KJI ranking per λ and where it reverses;
- observed KJI against its distribution under stratified imputation of unresolved gender (B = 1,000, seed `20260831`), and how often the cross-corpus ordering changes;
- a KJI specification curve over λ ∈ {0.25, 0.5, 0.75} × unresolved {exclude, impute} × weighting {raw, publication-year-normalised}, with the primary specification highlighted;
- a stability verdict using the plan's definition, and CSV downloads of aggregated results only.

**Post hoc additions (amendment 2026-12-20b).** Written after viewing real-data results and labelled as post hoc wherever they appear (a page toggle, on by default): year-normalised weights with centred 3-year windows for publication years with fewer than 5 documents (6 extra specifications, kept out of the planned stability verdict), a bootstrap 95% CI of the primary KJI (`bootstrap_observed`, B = 2,000), and Manski-type outer bounds of KJI over every female/male assignment of unresolved gender, reported next to the observed KJI as a different estimand.

These are descriptions of how the diagnostics depend on analyst choices, not confidence intervals and not rankings of epistemic justice. `scripts/render_plot_gallery.py` regenerates the example figures in `docs/figures/` from synthetic data only.

## Reproducibility utilities

- `scripts/kratos_analyze_csv.py`: record-level demographic audit, G=4 group metrics, corpus snapshot, and full-corpus citation concentration.
- `scripts/kratos_g4_sensitivity.py`: unresolved-gender sensitivity and matched-size resampling (CLI; the procedures live in `kratos_sensitivity.py`).
- `scripts/kratos_null_baseline.py`: exact resolved-set permutation calibration plus composition diagnostics.
- `scripts/kratos_manuscript_pipeline.py`: regenerates every manuscript-facing table from the demographic-audit CSVs with one software version (orchestration of existing functions only; seed conventions of the archive's SEEDS.md, per-corpus child streams for imputation-based procedures), plus `pipeline_snapshot.json` with input hashes, commit, versions and parameters.
- `kratos_diagnostics.py`: reusable implementation of null calibration, Monte Carlo summaries, and composition diagnostics.
- `pages/2_Robustness_diagnostics.py`: interactive multi-corpus robustness page with downloadable null summaries, permutation draws, and reproducibility snapshot.
- `tests/`: regression tests for geography resolution, fixed G=4 treatment, citation entropy, KCDI boundary behaviour, KJI architecture, resolved-set permutation calibration, and production-app startup.

The master stochastic seed is `20260831`. Principal permutation calibration defaults to `B=50,000` draws. The matched-size CLI deliberately passes `seed + 1` to its sampler, giving effective seed `20260832` under the manuscript default. Manuscript-grade analyses should record the effective seed, draw count, input hashes, and software revision used for each frozen output.

Record-level demographic-audit files are generated only as internal resolution/provenance outputs and are not part of the public reproducibility package. Public archived materials retain aggregate demographic-resolution summaries, sensitivity outputs, code, specifications, and fingerprints. A separate stratified manual gender-proxy audit was conducted during development, but its item-selection manifest, random-number seed, and item-level outcomes were not preserved in the archived materials; it is therefore not treated as independently reproducible validation evidence.

## Interpretation

KRATOS is a **recognition-comparability diagnostic**. Corpus-level values should not be read as direct rankings of epistemic justice. Cross-corpus interpretation should consider the accompanying corpus-conditional null calibration, common-window, matched-size, parameter, and unresolved-metadata sensitivity analyses.

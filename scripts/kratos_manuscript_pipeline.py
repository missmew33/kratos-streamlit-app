#!/usr/bin/env python3
"""Regenerate every manuscript-facing KRATOS output with one software version.

This script only ORCHESTRATES existing functions of ``kratos_core``,
``kratos_diagnostics`` and ``kratos_sensitivity``; it defines no metric. Inputs
are record-level KRATOS demographic-audit CSVs (licensed Scopus data are never
stored in the repository). Outputs are aggregated tables only, written with the
file names of the Zenodo v2.3 archive where an archived counterpart exists, plus
``pipeline_snapshot.json`` with every parameter and seed.

Seed conventions follow the archive's SEEDS.md (master seed 20260831):

* permutation calibrations (raw and year-normalised; global, biennium, exact
  year) and both marginal bootstraps: each call starts from the master seed;
* design-resolution curves: ``SeedSequence([seed, target_group])`` children;
* matched-size resampling: effective seed ``seed + 1`` (20260832);
* procedures that impute unresolved gender (metadata-resolution sensitivity,
  log decomposition, Phase 2 sensitivity) use the independent per-corpus child
  streams of the current ``kratos_sensitivity`` (plan amendment 2026-12-20);
* post hoc analyses (amendment 2026-12-20b) use their documented grandchild seeds.

Example::

    python scripts/kratos_manuscript_pipeline.py \\
        --corpus MICE=KRATOS_MICE_demographic_audit.csv \\
        --corpus Psychology=KRATOS_Psychology_demographic_audit.csv \\
        --corpus Climate=KRATOS_Climate_demographic_audit.csv \\
        --corpus Sustainable=KRATOS_Sustainable_demographic_audit.csv \\
        --design-corpus MICE --output-dir runs/final
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kratos_core import ALL_GROUPS, compute_citation_concentration, compute_kratos_fixed_g  # noqa: E402
from kratos_diagnostics import (  # noqa: E402
    PRIMARY_PERMUTATION_B,
    PRIMARY_SEED,
    bootstrap_observed,
    bootstrap_observed_fixed_composition,
    ceiling_decomposition,
    compare_null_designs,
    composition_diagnostics,
    design_resolution_curve,
    kratos_components,
    kratos_components_logratio,
    log_decomposition,
    publication_year_normalised_weights,
    strata_diagnostics,
)
import kratos_sensitivity as ks  # noqa: E402

GROUP_CODES = {group: i for i, group in enumerate(ALL_GROUPS)}
GROUP_SHORT = {0: "FN", 1: "FS", 2: "MN", 3: "MS"}
DESIGN_LABELS = {"global": "global", "biennium": "bienio", "exact_year": "anio"}
LAMBDAS = (0.25, 0.5, 0.75)
NULL_STATS = ("HC", "P", "KJI")
BOOT_OVERALL_STATS = ("HD", "HC", "KCDI", "Abar", "P", "P_S", "KJI")
BOOT_FIXED_STATS = ("HC", "KCDI", "P", "P_S", "KJI")
META_STATS = ("HD", "HC", "KCDI", "P", "Abar", "P_S", "KJI")


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_corpus(path: Path, weight_col: str) -> pd.DataFrame:
    frame = pd.read_csv(path, low_memory=False)
    missing = {"group", "gender_category", "region", weight_col} - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: not a KRATOS demographic audit (missing {sorted(missing)})")
    # As app._prepare_corpus does for enriched audits.
    frame[weight_col] = pd.to_numeric(frame[weight_col], errors="coerce").fillna(0.0).clip(lower=0.0)
    return frame


def resolved_arrays(frame: pd.DataFrame, weight_col: str, year_col: Optional[str] = None):
    """Group codes, raw weights (and years) of the resolved G=4 set, in file order."""
    resolved = frame[frame["group"].isin(ALL_GROUPS)]
    groups = resolved["group"].map(GROUP_CODES).to_numpy(dtype=int)
    cites = resolved[weight_col].to_numpy(dtype=float)
    years = None
    if year_col is not None:
        years = pd.to_numeric(resolved[year_col], errors="coerce").to_numpy()
        if np.isnan(years).any():
            raise ValueError("resolved records with a missing publication year")
        years = years.astype(int)
    return resolved, groups, cites, years


def normalised_weights(frame: pd.DataFrame, resolved: pd.DataFrame, weight_col: str, year_col: str) -> np.ndarray:
    """Locked year normalisation: complete corpus D as canonical frame, mean denominator."""
    return publication_year_normalised_weights(
        frame, resolved, year_col=year_col, canonical_weight_col=weight_col, resolved_weight_col=weight_col
    )


# ---------------------------------------------------------------------------
# Deterministic tables
# ---------------------------------------------------------------------------


def primary_metrics(corpora: Mapping[str, pd.DataFrame], weight_col: str) -> pd.DataFrame:
    rows = []
    for name, frame in corpora.items():
        _, d = compute_kratos_fixed_g(frame, group_col="group", weight_col=weight_col)
        comp = composition_diagnostics(frame, group_col="group", weight_col=weight_col)
        rows.append(
            {
                "corpus": name, "N": int(d["n_docs_input"]), "NR": int(d["n_docs_resolved"]),
                "coverage": d["demographic_coverage"], "HD": d["H_D_prime"], "HC": d["H_C_prime"],
                "KCDI": d["KCDI"], "Abar": comp["A_bar"], "P": d["P"], "P_S": comp["P_S"], "KJI": d["KJI"],
            }
        )
    return pd.DataFrame(rows)


def _log_recognition(p: np.ndarray, s: np.ndarray, cap: float = np.log(2.0)) -> np.ndarray:
    """Per-group recognition term of ``kratos_components_logratio`` (same expression)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.where((p > 0) & (s > 0), np.log(np.divide(s, p, out=np.ones(4), where=p > 0)), -np.inf)
    return np.where(np.isfinite(log_ratio), np.maximum(0.0, 1.0 - np.abs(log_ratio) / cap), 0.0)


def group_components(corpora: Mapping[str, pd.DataFrame], weight_col: str) -> pd.DataFrame:
    rows = []
    for name, frame in corpora.items():
        table, _ = compute_kratos_fixed_g(frame, group_col="group", weight_col=weight_col)
        table = table.set_index("Group").reindex(ALL_GROUPS)
        s_log = _log_recognition(table["doc_share"].to_numpy(float), table["weight_share"].to_numpy(float))
        for code, group in enumerate(ALL_GROUPS):
            r = table.loc[group]
            rows.append(
                {
                    "corpus": name, "group_code": code, "group": group, "n": int(r["n_docs"]),
                    "citation_weight": float(r["total_weight"]), "p_u": float(r["doc_share"]),
                    "s_u": float(r["weight_share"]), "A_u": float(r["A_factor"]), "S_u": float(r["S_factor"]),
                    "S_log_u": float(s_log[code]),
                }
            )
    return pd.DataFrame(rows)


def lambda_table(corpora: Mapping[str, pd.DataFrame], weight_col: str) -> pd.DataFrame:
    rows = []
    for name, frame in corpora.items():
        for lam in LAMBDAS:
            _, d = compute_kratos_fixed_g(frame, group_col="group", weight_col=weight_col, lambda_param=lam)
            rows.append({"corpus": name, "lambda": lam, "KCDI": d["KCDI"], "P": d["P"], "KJI": d["KJI"]})
    return pd.DataFrame(rows)


def functional_form(corpora: Mapping[str, pd.DataFrame], weight_col: str) -> pd.DataFrame:
    rows = []
    for name, frame in corpora.items():
        _, groups, cites, _ = resolved_arrays(frame, weight_col)
        primary = kratos_components(groups, cites)
        log = kratos_components_logratio(groups, cites)
        rows.append(
            {
                "Corpus": name, "KJI_primary": primary["KJI"], "P_log": log["P"], "KJI_log": log["KJI"],
                "percent_change_KJI": 100.0 * (log["KJI"] / primary["KJI"] - 1.0) if primary["KJI"] else np.nan,
            }
        )
    return pd.DataFrame(rows)


def common_window(corpora: Mapping[str, pd.DataFrame], weight_col: str, year_col: str, start: int, end: int) -> pd.DataFrame:
    rows = []
    for name, frame in corpora.items():
        years = pd.to_numeric(frame[year_col], errors="coerce")
        window = frame[(years >= start) & (years <= end)]
        _, d = compute_kratos_fixed_g(window, group_col="group", weight_col=weight_col)
        conc = compute_citation_concentration(window[weight_col])
        rows.append(
            {
                "Corpus": name, "N": int(d["n_docs_input"]), "N_R": int(d["n_docs_resolved"]),
                "Coverage": d["demographic_coverage"], "H_D_prime": d["H_D_prime"], "H_C_prime": d["H_C_prime"],
                "KCDI": d["KCDI"], "P": d["P"], "KJI": d["KJI"], "Top10_share": conc["top10_share"],
                "HHI": conc["HHI"], "Gini": conc["Gini"],
            }
        )
    return pd.DataFrame(rows)


def document_types(corpora: Mapping[str, pd.DataFrame], column: str = "Document Type") -> pd.DataFrame:
    rows = []
    for name, frame in corpora.items():
        if column not in frame.columns:
            continue
        counts = frame[column].fillna("missing").value_counts()
        for doc_type, n in counts.items():
            rows.append({"corpus": name, "document_type": doc_type, "n": int(n), "share": float(n / len(frame))})
    return pd.DataFrame(rows)


def imf_taxonomy(corpora: Mapping[str, pd.DataFrame], weight_col: str, taxonomy: pd.DataFrame) -> pd.DataFrame:
    """External-taxonomy sensitivity: gender x IMF Advanced/Emerging instead of GN/GS.

    ``taxonomy`` maps ``iso3`` to ``imf_class`` in {Advanced, Emerging}. The core is
    reused by labelling Advanced as the first and Emerging as the second region slot;
    outputs are reported with IMF labels.
    """
    mapping = dict(zip(taxonomy["iso3"].astype(str).str.upper(), taxonomy["imf_class"].astype(str)))
    bad = set(mapping.values()) - {"Advanced", "Emerging"}
    if bad:
        raise ValueError(f"imf_class must be Advanced or Emerging, got {sorted(bad)}")
    slot = {"Advanced": "Global North", "Emerging": "Global South"}
    rows = []
    for name, frame in corpora.items():
        iso = frame["country_iso3"].astype(str).str.upper()
        cls = iso.map(mapping)
        work = frame.assign(
            group_imf=np.where(
                frame["gender_category"].isin(["female", "male"]) & cls.notna(),
                frame["gender_category"].astype(str) + " x " + cls.map(slot).astype(str),
                "unresolved",
            )
        )
        table, d = compute_kratos_fixed_g(work, group_col="group_imf", weight_col=weight_col)
        n = table.set_index("Group")["n_docs"]
        rows.append(
            {
                "corpus": name, "N_R": int(d["n_docs_resolved"]), "H_D_prime": d["H_D_prime"],
                "H_C_prime": d["H_C_prime"], "KCDI": d["KCDI"], "P": d["P"], "KJI": d["KJI"],
                "n_FA": int(n["female x Global North"]), "n_FE": int(n["female x Global South"]),
                "n_MA": int(n["male x Global North"]), "n_ME": int(n["male x Global South"]),
                # Resolved gender with a country the taxonomy does not classify (excluded).
                "n_unmapped_country": int(
                    (frame["gender_category"].isin(["female", "male"]) & cls.isna()
                     & frame["country_iso3"].notna() & (iso.str.strip() != "") & (iso != "NAN")).sum()
                ),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Stochastic procedures
# ---------------------------------------------------------------------------


def null_calibration(corpora, weight_col, year_col, B, seed):
    """Global, biennium and exact-year permutation calibration, raw and year-normalised."""
    rows, structure = [], []
    for name, frame in corpora.items():
        resolved, groups, cites, years = resolved_arrays(frame, weight_col, year_col)
        scales = {"raw": cites, "norm": normalised_weights(frame, resolved, weight_col, year_col)}
        for scale, weights in scales.items():
            result = compare_null_designs(groups, weights, years, B=B, seed=seed, stats=NULL_STATS)
            for design, stats in result.items():
                for stat, values in stats.items():
                    rows.append({"corpus": name, "scale": scale, "design": DESIGN_LABELS[design], "stat": stat, **values})
        n_u = np.bincount(groups, minlength=4)
        for design, strata in {"global": np.zeros_like(years), "biennium": (years // 2) * 2, "exact_year": years}.items():
            diag = strata_diagnostics(cites, strata, groups)
            diag.pop("n_u")
            structure.append(
                {
                    **diag, "corpus": name, "design": design, "n_resolved": int(len(groups)),
                    "citation_mass": float(cites.sum()), "n_FN": int(n_u[0]), "n_FS": int(n_u[1]),
                    "n_MN": int(n_u[2]), "n_MS": int(n_u[3]),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(structure)


def design_resolution(frame, name, weight_col, year_col, M, B, seed):
    resolved, groups, cites, years = resolved_arrays(frame, weight_col, year_col)
    scales = {"raw": cites, "norm": normalised_weights(frame, resolved, weight_col, year_col)}
    rows = []
    for scale, weights in scales.items():
        for target in range(4):
            if not (groups == target).any():
                continue
            curve = design_resolution_curve(groups, weights, years, target_group=target, M=M, B=B, seed=seed, stats=NULL_STATS)
            for j, effect in enumerate(curve["effects"]):
                for stat in NULL_STATS:
                    rows.append(
                        {
                            "corpus": name, "scale": scale, "design": "exact_year", "target_group": GROUP_SHORT[target],
                            "effect": effect, "stat": stat, "detection_rate": curve["detection_rate"][stat][j],
                            "M": M, "B": B, "alpha": curve["alpha"],
                        }
                    )
    return pd.DataFrame(rows)


def bootstrap_stability(corpora, weight_col, B, seed):
    rows = []
    for name, frame in corpora.items():
        _, groups, cites, _ = resolved_arrays(frame, weight_col)
        for label, result in (
            ("overall_document", bootstrap_observed(groups, cites, B=B, seed=seed, stats=BOOT_OVERALL_STATS)),
            ("fixed_composition", bootstrap_observed_fixed_composition(groups, cites, B=B, seed=seed, stats=BOOT_FIXED_STATS)),
        ):
            for stat, v in result.items():
                rows.append(
                    {
                        "corpus": name, "bootstrap": label, "stat": stat, "observed": v["observed"],
                        "median": v["boot_median"], "q025": v["boot_q025"], "q975": v["boot_q975"], "B": B, "seed": seed,
                    }
                )
    return pd.DataFrame(rows)


def matched_size_draws(frame: pd.DataFrame, *, n: int, B: int, seed: int, weight_col: str) -> pd.DataFrame:
    """``kratos_sensitivity.matched_size_sensitivity`` with P_S added (same random sequence)."""
    if n > len(frame):
        raise ValueError(f"matched n={n} exceeds corpus size {len(frame)}")
    rng = np.random.default_rng(seed)
    rows = []
    for draw in range(B):
        if n == len(frame):
            sample = frame
        else:
            idx = rng.choice(frame.index.to_numpy(), size=n, replace=False)
            sample = frame.loc[idx]
        _, d = compute_kratos_fixed_g(sample, weight_col=weight_col)
        comp = composition_diagnostics(sample, weight_col=weight_col) if d["n_docs_resolved"] else {"P_S": 0.0}
        rows.append({"draw": draw, **{m: d[m] for m in ks.METRICS}, "P_S": comp["P_S"]})
    return pd.DataFrame(rows)


def matched_size(corpora, reference, weight_col, year_col, windows, B, seed):
    effective_seed = seed + 1
    names = {"demographic_coverage": "coverage", "H_D_prime": "HD", "H_C_prime": "HC", "KCDI": "KCDI", "P": "P", "P_S": "P_S", "KJI": "KJI"}
    rows = []
    for start, end in windows:
        def window(frame):
            years = pd.to_numeric(frame[year_col], errors="coerce")
            return frame[(years >= start) & (years <= end)]

        n = len(window(corpora[reference]))
        for name, frame in corpora.items():
            if name == reference:
                continue
            draws = matched_size_draws(window(frame), n=n, B=B, seed=effective_seed, weight_col=weight_col)
            row = {"Window": f"{start}-{end}", "Corpus": name, "n": n, "B": B, "seed": effective_seed}
            for metric, label in names.items():
                row[f"{label}_median"] = float(draws[metric].median())
                row[f"{label}_p025"] = float(draws[metric].quantile(0.025))
                row[f"{label}_p975"] = float(draws[metric].quantile(0.975))
            rows.append(row)
    return pd.DataFrame(rows)


def metadata_sensitivity(corpora, weight_col, B, seed):
    """Conditional gender-metadata imputation: component medians, log decomposition, corners.

    Uses the per-corpus child streams of ``kratos_sensitivity`` and replays its
    imputation sequence (``_iter_imputed_gender``); per-draw KJI equals
    ``stratified_gender_sensitivity`` (tested).
    """
    seeds = ks.corpus_seed_sequences(list(corpora), seed)
    sens_rows, dec_rows = [], []
    for name, frame in corpora.items():
        child = seeds[str(name)]
        _, groups0, cites0, _ = resolved_arrays(frame, weight_col)
        before = kratos_components(groups0, cites0)
        probabilities = ks._stratified_gender_probabilities(frame)
        rng = np.random.default_rng(child)
        weights = frame[weight_col].to_numpy(dtype=float)
        stats, contrib, errors = [], [], []
        for _, gender in ks._iter_imputed_gender(frame, probabilities, B, rng):
            labels = gender.astype(str) + " x " + frame["region"].astype(str)
            mask = labels.isin(ALL_GROUPS).to_numpy()
            after = kratos_components(labels[mask].map(GROUP_CODES).to_numpy(dtype=int), weights[mask])
            stats.append([after[k] for k in META_STATS])
            dec = log_decomposition(before, after)
            ceil = ceiling_decomposition(before, after)
            contrib.append([dec["HD"], dec["HC"], dec["P"], ceil["Abar"], ceil["P_over_Abar"]])
            errors.append(abs(dec["HD"] + dec["HC"] + dec["P"] - np.log(after["KJI"] / before["KJI"])))
        stats = np.asarray(stats)
        contrib = np.asarray(contrib)
        n_reallocated = int(
            (frame["region"].isin(["Global North", "Global South"]) & (frame["gender_category"] == "unknown")).sum()
        )
        corners = ks.unresolved_gender_bounds({name: frame}, weight_col=weight_col).iloc[0]
        row = {
            "Corpus": name, "B": B, "master_seed": seed, **ks.seed_record(child), "n_reallocated": n_reallocated,
            "p_female_GN": probabilities["Global North"], "p_female_GS": probabilities["Global South"],
        }
        for j, key in enumerate(META_STATS):
            row[f"{key}_median"] = float(np.median(stats[:, j]))
            row[f"{key}_p025"] = float(np.percentile(stats[:, j], 2.5))
            row[f"{key}_p975"] = float(np.percentile(stats[:, j], 97.5))
        row["KJI_all_female"] = float(corners["corner_KJI_GN_female_GS_female"])
        row["KJI_all_male"] = float(corners["corner_KJI_GN_male_GS_male"])
        sens_rows.append(row)
        dec_rows.append(
            {
                "Corpus": name, "0.5_dln_HD": float(np.median(contrib[:, 0])), "0.5_dln_HC": float(np.median(contrib[:, 1])),
                "dln_P": float(np.median(contrib[:, 2])), "dln_Abar": float(np.median(contrib[:, 3])),
                "dln_P_over_Abar": float(np.median(contrib[:, 4])), "P_S_primary": before["P_S"],
                "P_S_conditional_median": float(np.median(stats[:, META_STATS.index("P_S")])),
                "KJI_primary": before["KJI"], "KJI_conditional_median": float(np.median(stats[:, META_STATS.index("KJI")])),
                "identity_max_abs_error": float(max(errors)) if errors else 0.0,
            }
        )
    return pd.DataFrame(sens_rows), pd.DataFrame(dec_rows)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def run_pipeline(
    corpora: Mapping[str, pd.DataFrame],
    out: Path,
    *,
    weight_col: str = "_weight_numeric",
    year_col: str = "Year",
    seed: int = PRIMARY_SEED,
    B_null: int = PRIMARY_PERMUTATION_B,
    B_boot: int = 5000,
    B_impute: int = ks.IMPUTATION_B,
    B_matched: int = 1000,
    B_post_hoc_boot: int = ks.BOOTSTRAP_B,
    design_corpus: Optional[str] = None,
    M_design: int = 500,
    B_design: int = 999,
    common: Sequence[int] = (2010, 2025),
    matched_windows: Sequence[Sequence[int]] = ((2010, 2025), (2006, 2025)),
    imf: Optional[pd.DataFrame] = None,
    log=print,
) -> Dict[str, object]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    timings: Dict[str, float] = {}

    def save(frame: pd.DataFrame, filename: str) -> None:
        frame.to_csv(out / filename, index=False)

    def step(label, fn):
        t0 = time.time()
        log(f"[{datetime.now():%H:%M:%S}] {label}…")
        result = fn()
        timings[label] = round(time.time() - t0, 1)
        return result

    save(step("primary metrics", lambda: primary_metrics(corpora, weight_col)), "derived_primary_metrics.csv")
    save(step("group components", lambda: group_components(corpora, weight_col)), "KRATOS_group_components_primary.csv")
    save(step("lambda", lambda: lambda_table(corpora, weight_col)), "KRATOS_lambda_sensitivity_primary.csv")
    save(step("S_log", lambda: functional_form(corpora, weight_col)), "KRATOS_recognition_functional_form_sensitivity.csv")
    save(step("common window", lambda: common_window(corpora, weight_col, year_col, *common)), f"KRATOS_common_window_{common[0]}_{common[1]}.csv")
    save(step("document types", lambda: document_types(corpora)), "KRATOS_document_type_composition.csv")
    if imf is not None:
        save(step("IMF taxonomy", lambda: imf_taxonomy(corpora, weight_col, imf)), "KRATOS_external_taxonomy_IMF2025_sensitivity.csv")
    else:
        log("IMF taxonomy: skipped (no --imf-taxonomy file)")

    null, structure = step("null calibration", lambda: null_calibration(corpora, weight_col, year_col, B_null, seed))
    save(null, f"KRATOS_M5_B{B_null}_calibration_raw_normalized.csv")
    save(structure, "KRATOS_M5_structural_diagnostics_raw.csv")
    if design_corpus:
        save(
            step("design resolution", lambda: design_resolution(corpora[design_corpus], design_corpus, weight_col, year_col, M_design, B_design, seed)),
            f"KRATOS_M5_design_resolution_curves_{design_corpus}_exact_year.csv",
        )
        save(
            step("matched size", lambda: matched_size(corpora, design_corpus, weight_col, year_col, matched_windows, B_matched, seed)),
            f"KRATOS_matched_size_seed{seed + 1}.csv",
        )
    save(step("bootstrap stability", lambda: bootstrap_stability(corpora, weight_col, B_boot, seed)), "KRATOS_bootstrap_stability.csv")
    meta, decomposition = step("metadata sensitivity", lambda: metadata_sensitivity(corpora, weight_col, B_impute, seed))
    save(meta, "KRATOS_metadata_resolution_sensitivity.csv")
    save(decomposition, "KRATOS_metadata_log_decomposition.csv")

    sens = step(
        "Phase 2 + post hoc sensitivity",
        lambda: ks.run_sensitivity(
            corpora, B=B_impute, seed=seed, group_col="group", weight_col=weight_col, year_col=year_col,
            post_hoc=True, bootstrap_B=B_post_hoc_boot,
        ),
    )
    for key in ("random_streams", "lambda", "lambda_ranking", "imputation_summary", "imputation_pairs",
                "specification_curve", "multiverse_ranking", "bootstrap", "bootstrap_pairs", "bounds", "sparse_years"):
        if key in sens:
            save(sens[key], f"sensitivity_{key}.csv")

    return {
        "timings_seconds": timings,
        "stability": sens["stability"],
        "post_hoc_multiverse_specifications_changing_ranking": sens.get("post_hoc_multiverse_specifications_changing_ranking"),
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", action="append", required=True, metavar="NAME=PATH")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--weight-col", default="_weight_numeric")
    parser.add_argument("--year-col", default="Year")
    parser.add_argument("--seed", type=int, default=PRIMARY_SEED)
    parser.add_argument("--B-null", type=int, default=PRIMARY_PERMUTATION_B)
    parser.add_argument("--B-boot", type=int, default=5000)
    parser.add_argument("--B-impute", type=int, default=ks.IMPUTATION_B)
    parser.add_argument("--B-matched", type=int, default=1000)
    parser.add_argument("--B-post-hoc-boot", type=int, default=ks.BOOTSTRAP_B)
    parser.add_argument("--design-corpus", default=None)
    parser.add_argument("--M-design", type=int, default=500)
    parser.add_argument("--B-design", type=int, default=999)
    parser.add_argument("--common-window", type=int, nargs=2, default=(2010, 2025))
    parser.add_argument("--matched-window", type=str, action="append", default=None, metavar="START-END")
    parser.add_argument("--imf-taxonomy", type=Path, default=None, help="CSV with columns iso3, imf_class (Advanced/Emerging)")
    args = parser.parse_args(argv)

    paths = {}
    for item in args.corpus:
        name, _, path = item.partition("=")
        if not name or not path:
            raise SystemExit(f"--corpus expects NAME=PATH, got {item!r}")
        paths[name] = Path(path)
    corpora = {name: load_corpus(path, args.weight_col) for name, path in paths.items()}
    windows = [tuple(int(x) for x in w.split("-")) for w in (args.matched_window or ["2010-2025", "2006-2025"])]
    imf = pd.read_csv(args.imf_taxonomy) if args.imf_taxonomy else None

    started = datetime.now()
    result = run_pipeline(
        corpora, args.output_dir, weight_col=args.weight_col, year_col=args.year_col, seed=args.seed,
        B_null=args.B_null, B_boot=args.B_boot, B_impute=args.B_impute, B_matched=args.B_matched,
        B_post_hoc_boot=args.B_post_hoc_boot, design_corpus=args.design_corpus, M_design=args.M_design,
        B_design=args.B_design, common=tuple(args.common_window), matched_windows=windows, imf=imf,
    )

    def git(*cmd):
        return subprocess.run(["git", *cmd], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    snapshot = {
        "started": started.isoformat(timespec="seconds"),
        "finished": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "inputs": {name: {"path": str(path), "sha256": sha256(path), "rows": int(len(corpora[name]))} for name, path in paths.items()},
        "imf_taxonomy": {"path": str(args.imf_taxonomy), "sha256": sha256(args.imf_taxonomy)} if args.imf_taxonomy else None,
        "parameters": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k not in {"corpus"}},
        "seed_conventions": {
            "permutation_calibration": f"default_rng({args.seed}) per call (raw and year-normalised; global, biennium, exact year)",
            "design_resolution": f"SeedSequence([{args.seed}, target_group]).spawn(len(effects) * M)",
            "bootstrap_stability": f"default_rng({args.seed}) per call",
            "matched_size": f"effective seed {args.seed + 1}",
            "imputation_based": f"per-corpus child streams SeedSequence({args.seed}).spawn(k), alphabetical (amendment 2026-12-20)",
            "post_hoc_bootstrap": f"grandchild SeedSequence({args.seed}, spawn_key=(i, 0)) (amendment 2026-12-20b)",
        },
        **result,
    }
    (args.output_dir / "pipeline_snapshot.json").write_text(json.dumps(snapshot, indent=2, ensure_ascii=False, default=str))
    print(json.dumps({"timings_seconds": result["timings_seconds"], "stability": result["stability"]}, indent=1, default=str))


if __name__ == "__main__":
    main()

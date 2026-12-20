"""Tests for kratos_sensitivity (Phase 2, exploratory). Synthetic data only."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import kratos_sensitivity as ks
from kratos_core import compute_kratos_fixed_g

ROOT = Path(__file__).resolve().parents[1]


def synthetic_audit(n: int = 240, seed: int = 3, *, female_share: float = 0.4) -> pd.DataFrame:
    """Pre-enriched record-level audit frame with unresolved states and a Year column."""
    rng = np.random.default_rng(seed)
    gender = rng.choice(["female", "male", "unknown"], size=n, p=[female_share, 0.85 - female_share, 0.15])
    region = rng.choice(["Global North", "Global South", "unknown"], size=n, p=[0.6, 0.32, 0.08])
    year = rng.integers(2012, 2025, size=n)
    boost = np.where(region == "Global North", 1.5, 1.0)
    cites = np.floor(rng.lognormal(1.0, 1.1, size=n) * boost * (1 + (2025 - year) / 8)).astype(int)
    return pd.DataFrame(
        {
            "gender_category": gender,
            "region": region,
            "group": [f"{g} x {r}" for g, r in zip(gender, region)],
            "Year": year,
            "Cited by": cites,
        }
    )


# ---------------------------------------------------------------------------
# Frozen reference: the implementation of scripts/kratos_g4_sensitivity.py on
# main before the move (copied verbatim). The moved functions must match it.
# ---------------------------------------------------------------------------
REF_METRICS = ["demographic_coverage", "H_D_prime", "H_C_prime", "KCDI", "P", "R", "KJI"]


def _ref_stratified_gender_sensitivity(df, *, B, seed, weight_col):
    rng = np.random.default_rng(seed)
    probabilities = {}
    for region in ("Global North", "Global South"):
        resolved = df[(df["region"] == region) & df["gender_category"].isin(["female", "male"])]
        probabilities[region] = (
            float((resolved["gender_category"] == "female").mean()) if len(resolved) else 0.5
        )

    rows = []
    for draw in range(B):
        work = df.copy()
        gender = work["gender_category"].copy()
        for region, p_female in probabilities.items():
            mask = (work["region"] == region) & (gender == "unknown")
            gender.loc[mask] = np.where(
                rng.random(int(mask.sum())) < p_female,
                "female",
                "male",
            )
        work["group_sensitivity"] = gender.astype(str) + " x " + work["region"].astype(str)
        _, details = compute_kratos_fixed_g(work, group_col="group_sensitivity", weight_col=weight_col)
        rows.append({"draw": draw, **{metric: details[metric] for metric in REF_METRICS}})

    probability_table = pd.DataFrame(
        [{"region": region, "observed_resolved_female_share": p} for region, p in probabilities.items()]
    )
    return pd.DataFrame(rows), probability_table


def _ref_matched_size_sensitivity(df, *, n, B, seed, weight_col):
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
        rows.append({"draw": draw, **{metric: details[metric] for metric in REF_METRICS}})
    return pd.DataFrame(rows)


def test_moved_stratified_gender_sensitivity_matches_original():
    df = synthetic_audit()
    draws, probs = ks.stratified_gender_sensitivity(df, B=40, seed=20260831, weight_col="Cited by")
    ref_draws, ref_probs = _ref_stratified_gender_sensitivity(df, B=40, seed=20260831, weight_col="Cited by")
    pd.testing.assert_frame_equal(draws, ref_draws)
    pd.testing.assert_frame_equal(probs, ref_probs)


def test_moved_matched_size_sensitivity_matches_original():
    df = synthetic_audit()
    out = ks.matched_size_sensitivity(df, n=150, B=30, seed=20260832, weight_col="Cited by")
    ref = _ref_matched_size_sensitivity(df, n=150, B=30, seed=20260832, weight_col="Cited by")
    pd.testing.assert_frame_equal(out, ref)
    with pytest.raises(ValueError):
        ks.matched_size_sensitivity(df, n=len(df) + 1, B=1, seed=1, weight_col="Cited by")


def test_script_outputs_unchanged_after_move(tmp_path):
    df = synthetic_audit()
    audit = tmp_path / "audit.csv"
    df.to_csv(audit, index=False)
    out = tmp_path / "out"
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "kratos_g4_sensitivity.py"), str(audit),
         "--output-dir", str(out), "--B", "25", "--matched-n", "120"],
        check=True, env=env, cwd=tmp_path,
    )
    reread = pd.read_csv(audit)
    ref_draws, ref_probs = _ref_stratified_gender_sensitivity(reread, B=25, seed=20260831, weight_col="Cited by")
    ref_matched = _ref_matched_size_sensitivity(reread, n=120, B=25, seed=20260832, weight_col="Cited by")
    pd.testing.assert_frame_equal(pd.read_csv(out / "gender_sensitivity_draws.csv"), ref_draws, check_dtype=False)
    pd.testing.assert_frame_equal(pd.read_csv(out / "gender_sensitivity_probabilities.csv"), ref_probs, check_dtype=False)
    pd.testing.assert_frame_equal(pd.read_csv(out / "matched_size_draws.csv"), ref_matched, check_dtype=False)


# ---------------------------------------------------------------------------
# 1. Lambda sensitivity
# ---------------------------------------------------------------------------


@pytest.fixture()
def corpora():
    return {
        "Corpus A": synthetic_audit(260, 5, female_share=0.30),
        "Corpus B": synthetic_audit(220, 6, female_share=0.45),
        "Corpus C": synthetic_audit(240, 7, female_share=0.38),
    }


def test_lambda_grid_is_fixed_by_plan():
    assert ks.LAMBDA_GRID == (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
    assert ks.SENSITIVITY_SEED == 20260831
    assert ks.IMPUTATION_B == 1000


def test_lambda_half_reproduces_core(corpora):
    table = ks.lambda_sensitivity(corpora)
    primary = table[table["is_primary_lambda"]].set_index("corpus")
    assert len(primary) == 3
    for name, frame in corpora.items():
        _, details = compute_kratos_fixed_g(frame)  # core default lambda = 0.5
        for metric in ("H_D_prime", "H_C_prime", "P", "KCDI", "KJI"):
            assert primary.loc[name, metric] == pytest.approx(details[metric], abs=1e-15)


def test_kji_never_exceeds_kcdi_on_grid(corpora):
    table = ks.lambda_sensitivity(corpora)
    assert len(table) == 3 * len(ks.LAMBDA_GRID)
    assert (table["KJI"] <= table["KCDI"] + 1e-12).all()
    assert table["KJI"].between(0, 1).all() and table["KCDI"].between(0, 1).all()


def test_ranking_by_lambda_flags_reversals():
    table = pd.DataFrame(
        {
            "corpus": ["X", "Y", "Z"] * 3,
            "lambda": [0.0] * 3 + [0.5] * 3 + [1.0] * 3,
            "KJI": [0.2, 0.5, 0.1, 0.4, 0.3, 0.1, 0.6, 0.3, 0.3],
        }
    )
    ranks = ks.ranking_by_lambda(table).set_index("lambda")
    assert ranks.loc[0.5, "ranking"] == "X > Y > Z"
    assert ranks.loc[0.5, "same_as_primary"]
    assert ranks.loc[0.0, "ranking"] == "Y > X > Z"
    assert ranks.loc[0.0, "reversals_vs_primary"] == "X ↔ Y"
    assert ranks.loc[0.5, "reversals_vs_previous"] == "Y ↔ X"
    # Y and Z tie at lambda=1: a tie is not a reversal.
    assert ranks.loc[1.0, "ranking"] == "X > Y = Z"
    assert ranks.loc[1.0, "same_as_primary"]
    assert ranks.loc[1.0, "reversals_vs_previous"] == ""


def test_lambda_figure_values(corpora):
    from kratos_plots import SENSITIVITY_NOTE, lambda_sensitivity_figure

    table = ks.lambda_sensitivity(corpora)
    fig = lambda_sensitivity_figure(table)
    assert len(fig.data) == 6  # 3 corpora x (KCDI, KJI)
    kji_a = [t for t in fig.data if t.name == "Corpus A" and t.xaxis == "x2"][0]
    expected = table[table["corpus"] == "Corpus A"].sort_values("lambda")["KJI"].tolist()
    assert list(kji_a.y) == pytest.approx(expected)
    vlines = [s for s in fig.layout.shapes if s.name == "primary_lambda"]
    assert len(vlines) == 2 and all(s.x0 == 0.5 for s in vlines)
    footnote = [a.text for a in fig.layout.annotations if a.name == "footnote"][0]
    assert SENSITIVITY_NOTE in footnote


# ---------------------------------------------------------------------------
# 2. Imputation
# ---------------------------------------------------------------------------


def test_imputation_sensitivity_matches_moved_procedure_and_is_reproducible(corpora):
    summary, draws = ks.imputation_sensitivity(corpora, B=30, seed=20260831)
    again_summary, again_draws = ks.imputation_sensitivity(corpora, B=30, seed=20260831)
    pd.testing.assert_frame_equal(summary, again_summary)
    pd.testing.assert_frame_equal(draws, again_draws)
    other_summary, _ = ks.imputation_sensitivity(corpora, B=30, seed=1)
    assert not other_summary["imputed_KJI_median"].equals(summary["imputed_KJI_median"])

    a = corpora["Corpus A"]
    direct, _ = ks.stratified_gender_sensitivity(a, B=30, seed=20260831, weight_col="Cited by")
    from_long = draws[draws["corpus"] == "Corpus A"].drop(columns="corpus").reset_index(drop=True)
    pd.testing.assert_frame_equal(from_long, direct)

    _, details = compute_kratos_fixed_g(a)
    row = summary.set_index("corpus").loc["Corpus A"]
    assert row["observed_KJI"] == pytest.approx(details["KJI"])
    assert row["imputed_KJI_median"] == pytest.approx(direct["KJI"].median())
    assert (draws["KJI"] <= draws["KCDI"] + 1e-12).all()
    assert (draws["demographic_coverage"] >= summary["observed_coverage"].min() - 1e-12).all()


def test_ranking_stability_counts_reversals():
    summary = pd.DataFrame({"corpus": ["X", "Y"], "observed_KJI": [0.5, 0.4]})
    draws = pd.DataFrame(
        {
            "corpus": ["X", "Y"] * 4,
            "draw": [0, 0, 1, 1, 2, 2, 3, 3],
            "KJI": [0.5, 0.4, 0.3, 0.45, 0.6, 0.6, 0.55, 0.2],
        }
    )
    share, pairs = ks.ranking_stability_under_imputation(summary, draws)
    assert share == pytest.approx(0.25)  # only draw 1 reverses; draw 2 is a tie
    assert pairs.loc[0, "share_of_draws_reversed"] == pytest.approx(0.25)
    assert pairs.loc[0, "corpus_higher_observed"] == "X"


def test_imputation_figure_values(corpora):
    from kratos_plots import imputation_distribution_figure

    summary, draws = ks.imputation_sensitivity(corpora, B=20, seed=20260831)
    share, _ = ks.ranking_stability_under_imputation(summary, draws)
    fig = imputation_distribution_figure(draws, summary, share_ranking_changed=share)
    boxes = [t for t in fig.data if t.type == "box"]
    assert len(boxes) == 3
    assert list(boxes[1].y) == pytest.approx(draws[draws["corpus"] == "Corpus B"]["KJI"].tolist())
    observed = [t for t in fig.data if t.type == "scatter"][0]
    assert list(observed.y) == pytest.approx(summary["observed_KJI"].tolist())
    note = [a.text for a in fig.layout.annotations if a.name == "ranking_change"][0]
    assert f"{share:.1%} of 20 imputed draws" in note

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

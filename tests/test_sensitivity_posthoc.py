"""Tests for the post hoc additions (amendment 2026-12-20b). Synthetic data only."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import kratos_sensitivity as ks
from kratos_core import compute_kratos_fixed_g
from kratos_diagnostics import bootstrap_observed, publication_year_normalised_weights
from test_sensitivity import synthetic_audit


@pytest.fixture()
def corpora():
    return {
        "Corpus B": synthetic_audit(220, 6, female_share=0.45),
        "Corpus A": synthetic_audit(260, 5, female_share=0.30),
        "Corpus C": synthetic_audit(240, 7, female_share=0.38),
    }


# ---------------------------------------------------------------------------
# (a) 3-year windows for sparse publication years
# ---------------------------------------------------------------------------


def test_window_weights_equal_yearly_weights_without_sparse_years():
    frame = synthetic_audit(600, 11)
    assert ks.sparse_years(frame) == []
    kw = dict(year_col="Year", canonical_weight_col="Cited by", resolved_weight_col="Cited by")
    np.testing.assert_array_equal(
        ks.publication_year_window_weights(frame, frame, **kw),
        publication_year_normalised_weights(frame, frame, **kw),
    )


def test_window_weights_pool_only_sparse_years():
    frame = pd.DataFrame(
        {
            "Year": [2010] * 6 + [2011] * 2 + [2012] * 5 + [np.nan],
            "Cited by": [1, 2, 3, 4, 5, 6] + [10, 30] + [2, 2, 2, 2, 2] + [9],
        }
    )
    assert ks.sparse_years(frame) == [2011]
    weights = ks.publication_year_window_weights(frame, frame, canonical_weight_col="Cited by", resolved_weight_col="Cited by")
    window_mean = frame.loc[frame["Year"].between(2010, 2012), "Cited by"].mean()
    np.testing.assert_allclose(weights[6:8], np.array([10, 30]) / window_mean)
    np.testing.assert_allclose(weights[:6], np.arange(1, 7) / 3.5)  # own one-year mean
    np.testing.assert_allclose(weights[8:13], 1.0)
    assert weights[13] == 0.0  # missing year


def test_post_hoc_specifications_are_flagged_and_default_is_unchanged(corpora):
    frame = corpora["Corpus A"]
    base = ks.specification_curve(frame, B=10)
    assert "post_hoc" not in base.columns and len(base) == 12
    extended = ks.specification_curve(frame, B=10, post_hoc=True)
    assert len(extended) == 18
    assert extended["post_hoc"].sum() == 6
    assert set(extended.loc[extended["post_hoc"], "weighting"]) == {ks.WINDOW_WEIGHTING}
    shared = extended[~extended["post_hoc"]].drop(columns="post_hoc").reset_index(drop=True)
    pd.testing.assert_frame_equal(shared, base)
    # No sparse years in this frame, so windows equal the yearly specifications.
    yearly = extended[extended["weighting"] == "year-normalised"]["KJI"].to_numpy()
    windowed = extended[extended["weighting"] == ks.WINDOW_WEIGHTING]["KJI"].to_numpy()
    np.testing.assert_allclose(windowed, yearly)


def test_post_hoc_specifications_do_not_enter_planned_verdict(corpora):
    results = ks.run_sensitivity(corpora, B=12, post_hoc=True, bootstrap_B=50)
    planned = ks.run_sensitivity(corpora, B=12)
    assert results["stability"] == planned["stability"]
    assert "post_hoc_multiverse_specifications_changing_ranking" in results
    ranks = results["multiverse_ranking"]
    assert ranks["post_hoc"].sum() == 6


# ---------------------------------------------------------------------------
# (b) Bootstrap of the primary specification
# ---------------------------------------------------------------------------


def test_bootstrap_uses_grandchild_seed_and_is_reproducible(corpora):
    first = ks.bootstrap_primary(corpora, B=200)
    second = ks.bootstrap_primary(dict(reversed(list(corpora.items()))), B=200)
    pd.testing.assert_frame_equal(
        first.sort_values("corpus").reset_index(drop=True), second.sort_values("corpus").reset_index(drop=True)
    )
    row = first.set_index("corpus").loc["Corpus B"]
    assert row["seed_spawn_key"] == "(1, 0)"  # alphabetical index 1, first grandchild
    frame = corpora["Corpus B"]
    resolved = frame[frame["group"].isin(ks.ALL_GROUPS)]
    codes = resolved["group"].map({g: i for i, g in enumerate(ks.ALL_GROUPS)}).to_numpy()
    direct = bootstrap_observed(
        codes, resolved["Cited by"].to_numpy(float), B=200, lam=0.5,
        seed=np.random.SeedSequence(20260831, spawn_key=(1, 0)), stats=("KCDI", "P", "KJI"),
    )["KJI"]
    assert row["ci95_low_KJI"] == direct["boot_q025"] and row["ci95_high_KJI"] == direct["boot_q975"]
    _, core = compute_kratos_fixed_g(frame, group_col="group", weight_col="Cited by")
    assert row["observed_KJI"] == pytest.approx(core["KJI"], abs=1e-12)
    assert row["ci95_low_KJI"] <= row["boot_median_KJI"] <= row["ci95_high_KJI"]
    other = ks.bootstrap_primary(corpora, B=200, seed=7)
    assert not np.allclose(other["ci95_low_KJI"], first["ci95_low_KJI"])


# ---------------------------------------------------------------------------
# (c) Manski-type outer bounds
# ---------------------------------------------------------------------------


def test_vectorised_kji_matches_core():
    rng = np.random.default_rng(0)
    for _ in range(40):
        n = rng.integers(0, 6, size=4)
        n[rng.integers(0, 4)] = max(n.max(), 1)
        frame = pd.DataFrame(
            {
                "group": np.repeat(ks._CELL_ORDER, n),
                "Cited by": rng.integers(0, 20, size=int(n.sum())),
            }
        )
        c = frame.groupby("group")["Cited by"].sum().reindex(ks._CELL_ORDER, fill_value=0).to_numpy(float)
        for lam in (0.0, 0.3, 0.5, 1.0):
            _, d = compute_kratos_fixed_g(frame, group_col="group", weight_col="Cited by", lambda_param=lam)
            assert float(ks._kji_from_cells(n, c, lam)) == pytest.approx(d["KJI"], abs=1e-12)


def test_bounds_contain_imputed_draws_median_and_corners(corpora):
    summary, draws = ks.imputation_sensitivity(corpora, B=150)
    bounds = ks.unresolved_gender_bounds(corpora, imputation_summary=summary).set_index("corpus")
    assert (bounds["bound_type"] == "outer (continuous relaxation)").all()
    for name in corpora:
        row = bounds.loc[name]
        kji = draws.loc[draws["corpus"] == name, "KJI"]
        assert row["KJI_lower"] <= kji.min() + 1e-12 and kji.max() <= row["KJI_upper"] + 1e-12
        assert row["KJI_lower"] <= row["imputed_KJI_median"] <= row["KJI_upper"]
        corners = [row[c] for c in row.index if c.startswith("corner_KJI_")]
        assert len(corners) == 4
        assert all(row["KJI_lower"] - 1e-12 <= v <= row["KJI_upper"] + 1e-12 for v in corners)
        # The observed value is a different estimand: reported, not required inside.
        assert np.isfinite(row["observed_KJI_resolved_set"])
        for kind in ("argmin", "argmax"):
            assert 0 <= row[f"{kind}_k_female_GN"] <= row["n_unresolved_gender_GN"]
            assert 0 <= row[f"{kind}_k_female_GS"] <= row["n_unresolved_gender_GS"]


def _small_corpus() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    resolved = pd.DataFrame(
        {
            "gender_category": ["female"] * 6 + ["male"] * 9 + ["female"] * 2 + ["male"] * 4,
            "region": ["Global North"] * 15 + ["Global South"] * 6,
        }
    )
    unknown = pd.DataFrame(
        {"gender_category": ["unknown"] * 13, "region": ["Global North"] * 7 + ["Global South"] * 6}
    )
    frame = pd.concat([resolved, unknown], ignore_index=True)
    frame["Cited by"] = rng.integers(0, 40, size=len(frame))
    frame["group"] = frame["gender_category"] + " x " + frame["region"]
    return frame


def _exhaustive_extremes(frame: pd.DataFrame) -> tuple[float, float]:
    n0, c0, unknown = ks._bounds_inputs(frame, "Cited by")
    gn, gs = unknown["Global North"], unknown["Global South"]
    values = []
    for mask_gn in itertools.product((0, 1), repeat=gn.size):
        k_gn, c_gn = sum(mask_gn), float(np.dot(mask_gn, gn))
        for mask_gs in itertools.product((0, 1), repeat=gs.size):
            k_gs, c_gs = sum(mask_gs), float(np.dot(mask_gs, gs))
            n = n0 + [k_gn, gn.size - k_gn, k_gs, gs.size - k_gs]
            c = c0 + [c_gn, gn.sum() - c_gn, c_gs, gs.sum() - c_gs]
            values.append((n, c))
    n = np.array([v[0] for v in values])
    c = np.array([v[1] for v in values])
    kji = ks._kji_from_cells(n, c)
    return float(kji.min()), float(kji.max())


def test_outer_bound_contains_exhaustive_discrete_bounds():
    frame = _small_corpus()
    exact_min, exact_max = _exhaustive_extremes(frame)  # 2**13 discrete assignments
    row = ks.unresolved_gender_bounds({"small": frame}).iloc[0]
    assert row["KJI_lower"] <= exact_min + 1e-12
    assert row["KJI_upper"] >= exact_max - 1e-12
    # Widening due to the continuous relaxation stays small on this corpus.
    assert (exact_min - row["KJI_lower"]) + (row["KJI_upper"] - exact_max) < 0.05


def test_exhaustive_enumeration_agrees_with_core_on_samples():
    frame = _small_corpus()
    rng = np.random.default_rng(3)
    unknown_idx = frame.index[frame["gender_category"] == "unknown"]
    n0, c0, unknown = ks._bounds_inputs(frame, "Cited by")
    for _ in range(10):
        gender = frame["gender_category"].copy()
        gender[unknown_idx] = rng.choice(["female", "male"], size=len(unknown_idx))
        assigned = frame.assign(g=gender + " x " + frame["region"])
        _, d = compute_kratos_fixed_g(assigned, group_col="g", weight_col="Cited by")
        cells = assigned.groupby("g")["Cited by"].agg(["size", "sum"]).reindex(ks._CELL_ORDER, fill_value=0)
        assert float(ks._kji_from_cells(cells["size"].to_numpy(float), cells["sum"].to_numpy(float))) == pytest.approx(
            d["KJI"], abs=1e-12
        )


def test_run_sensitivity_post_hoc_outputs_are_aggregated(corpora):
    results = ks.run_sensitivity(corpora, B=12, post_hoc=True, bootstrap_B=50)
    for key in ("bootstrap", "bounds", "sparse_years"):
        table = results[key]
        assert len(table) == len(corpora)
        assert not {"gender_category", "region", "group", "Cited by", "Year"} & set(table.columns)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def test_bounds_figure_shows_ci_bounds_corners_and_notes(corpora):
    from kratos_plots import BOUNDS_NOTE, POST_HOC_NOTE, imputation_bounds_figure

    results = ks.run_sensitivity(corpora, B=20, post_hoc=True, bootstrap_B=50)
    fig = imputation_bounds_figure(
        results["imputation_draws"], results["imputation_summary"], bootstrap=results["bootstrap"],
        bounds=results["bounds"], share_ranking_changed=results["imputation_share_ranking_changed"],
    )
    names = {t.name for t in fig.data}
    assert "Observed KJI, resolved set (bootstrap 95% CI)" in names
    assert "Bounds over assignments (outer)" in names
    observed = next(t for t in fig.data if t.name.startswith("Observed"))
    assert observed.error_y.array is not None
    corners = next(t for t in fig.data if t.name.startswith("Region-level corners"))
    assert len(corners.y) == 4 * len(corpora)
    footnote = next(a for a in fig.layout.annotations if a.name == "footnote").text
    assert BOUNDS_NOTE in footnote and POST_HOC_NOTE in footnote


def test_spec_curve_figure_marks_post_hoc_specifications(corpora):
    from kratos_plots import specification_curve_figure

    table = ks.specification_curve(corpora["Corpus A"], B=10, post_hoc=True)
    fig = specification_curve_figure(table, corpus="Corpus A")
    symbols = list(fig.data[0].marker.symbol)
    assert symbols.count("circle-open") == 6
    assert any(t.name == "option: Weights: 3-yr windows (post hoc)" for t in fig.data)
    assert any(a.name == "post_hoc_legend" for a in fig.layout.annotations)
    plain = specification_curve_figure(ks.specification_curve(corpora["Corpus A"], B=10), corpus="Corpus A")
    assert not any(t.name == "option: Weights: 3-yr windows (post hoc)" for t in plain.data)


# ---------------------------------------------------------------------------
# Review adjustments: sparse after windowing, pairwise bootstrap, toggle default
# ---------------------------------------------------------------------------


def test_sparse_after_windowing_is_reported():
    frame = pd.DataFrame(
        {
            "Year": [2010] * 1 + [2011] * 1 + [2012] * 1 + [2014] * 2 + [2015] * 6 + [2016] * 6,
            "Cited by": 1,
        }
    )
    table = ks.sparse_year_table({"x": frame, "none": synthetic_audit(600, 11)}).set_index("corpus")
    assert table.loc["x", "sparse_years"] == "2010, 2011, 2012, 2014"
    # 2010: {2010, 2011} = 2 docs; 2011: 3 docs; 2012: 2 docs ({2011, 2012}); 2014: 8 docs.
    assert table.loc["x", "sparse_after_windowing"] == "2010, 2011, 2012"
    assert table.loc["x", "n_sparse_after_windowing"] == 3
    assert table.loc["none", "n_sparse_years"] == 0 and table.loc["none", "n_sparse_after_windowing"] == 0


def test_bootstrap_draws_replay_bootstrap_observed(corpora):
    frame = corpora["Corpus A"]
    groups, cites = ks._resolved_codes(frame, "group", "Cited by")
    seed = np.random.SeedSequence(20260831, spawn_key=(0, 0))
    draws = ks.bootstrap_kji_draws(groups, cites, B=300, seed=seed)
    ref = bootstrap_observed(groups, cites, B=300, lam=0.5, seed=seed, stats=("KJI",))["KJI"]
    assert np.percentile(draws, 2.5) == ref["boot_q025"]
    assert np.percentile(draws, 97.5) == ref["boot_q975"]
    assert np.median(draws) == ref["boot_median"]


def test_bootstrap_pairwise_shares_and_intervals(corpora):
    pairs = ks.bootstrap_pairwise(corpora, B=300)
    assert len(pairs) == 3
    primary = ks.bootstrap_primary(corpora, B=300).set_index("corpus")["observed_KJI"]
    for row in pairs.itertuples():
        assert primary[row.corpus_higher_observed] >= primary[row.corpus_lower_observed]
        assert row.observed_difference == pytest.approx(
            primary[row.corpus_higher_observed] - primary[row.corpus_lower_observed], abs=1e-12
        )
        assert 0.0 <= row.share_draws_order_maintained <= 1.0
        assert row.ci95_low_difference <= row.ci95_high_difference
    again = ks.bootstrap_pairwise(dict(reversed(list(corpora.items()))), B=300)
    key = ["corpus_higher_observed", "corpus_lower_observed"]
    pd.testing.assert_frame_equal(
        pairs.sort_values(key).reset_index(drop=True), again.sort_values(key).reset_index(drop=True)
    )


def test_identical_corpora_are_not_reported_as_ordered():
    frame = synthetic_audit(300, 4)
    pairs = ks.bootstrap_pairwise({"X": frame, "Y": frame.copy()}, B=200)
    row = pairs.iloc[0]
    assert row["observed_tie"]
    # Independent samples of the same corpus: neither order dominates.
    assert 0.2 < row["share_draws_order_maintained"] < 0.8
    assert row["ci95_low_difference"] < 0 < row["ci95_high_difference"]


def test_post_hoc_toggle_is_off_by_default():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "pages" / "4_Sensitivity.py"), default_timeout=60).run()
    toggle = next(t for t in at.toggle if t.label == "Include post hoc analyses")
    assert toggle.value is False

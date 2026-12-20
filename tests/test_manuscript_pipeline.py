"""Tests for scripts/kratos_manuscript_pipeline.py (orchestration only). Synthetic data only."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import kratos_manuscript_pipeline as mp  # noqa: E402
import kratos_sensitivity as ks  # noqa: E402
from kratos_core import compute_kratos_fixed_g  # noqa: E402
from kratos_diagnostics import compare_null_designs  # noqa: E402

ISO = {"Global North": ["ESP", "USA", "DEU"], "Global South": ["BRA", "IND", "CHN"]}


def synthetic_audit(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    gender = rng.choice(["female", "male", "unknown"], size=n, p=[0.38, 0.45, 0.17])
    region = rng.choice(["Global North", "Global South", "unknown"], size=n, p=[0.6, 0.34, 0.06])
    iso = [rng.choice(ISO[r]) if r in ISO else "" for r in region]
    year = rng.integers(2006, 2026, size=n)
    cites = np.floor(rng.lognormal(1.0, 1.1, size=n) * (1 + (2025 - year) / 8)).astype(int)
    return pd.DataFrame(
        {
            "Year": year, "Document Type": "Article", "gender_category": gender, "region": region,
            "country_iso3": iso, "group": [f"{g} x {r}" for g, r in zip(gender, region)], "_weight_numeric": cites,
        }
    )


QUICK = dict(B_null=40, B_boot=30, B_impute=25, B_matched=15, B_post_hoc_boot=30, M_design=2, B_design=9)


@pytest.fixture(scope="module")
def corpora():
    return {"Small": synthetic_audit(90, 1), "Large A": synthetic_audit(400, 2), "Large B": synthetic_audit(350, 3)}


@pytest.fixture(scope="module")
def run(tmp_path_factory, corpora):
    out = tmp_path_factory.mktemp("pipeline")
    imf = pd.DataFrame({"iso3": ["ESP", "USA", "DEU", "BRA", "IND", "CHN"], "imf_class": ["Advanced"] * 3 + ["Emerging"] * 3})
    result = mp.run_pipeline(corpora, out, design_corpus="Small", imf=imf, log=lambda *_: None, **QUICK)
    return out, result


def test_all_outputs_are_written(run):
    out, result = run
    expected = {
        "derived_primary_metrics.csv", "KRATOS_group_components_primary.csv", "KRATOS_lambda_sensitivity_primary.csv",
        "KRATOS_recognition_functional_form_sensitivity.csv", "KRATOS_common_window_2010_2025.csv",
        "KRATOS_document_type_composition.csv", "KRATOS_external_taxonomy_IMF2025_sensitivity.csv",
        "KRATOS_M5_B40_calibration_raw_normalized.csv", "KRATOS_M5_structural_diagnostics_raw.csv",
        "KRATOS_M5_design_resolution_curves_Small_exact_year.csv", "KRATOS_matched_size_seed20260832.csv",
        "KRATOS_bootstrap_stability.csv", "KRATOS_metadata_resolution_sensitivity.csv",
        "KRATOS_metadata_log_decomposition.csv", "sensitivity_bootstrap_pairs.csv", "sensitivity_bounds.csv",
        "sensitivity_sparse_years.csv", "sensitivity_multiverse_ranking.csv",
    }
    assert expected <= {p.name for p in out.iterdir()}
    assert set(result["timings_seconds"])
    for path in out.glob("*.csv"):
        frame = pd.read_csv(path)
        assert not {"gender_category", "country_iso3", "_weight_numeric"} & set(frame.columns), path.name


def test_primary_table_reproduces_core(run, corpora):
    out, _ = run
    table = pd.read_csv(out / "derived_primary_metrics.csv").set_index("corpus")
    for name, frame in corpora.items():
        _, d = compute_kratos_fixed_g(frame, weight_col="_weight_numeric")
        assert table.loc[name, "KJI"] == pytest.approx(d["KJI"], abs=1e-15)
        assert table.loc[name, "NR"] == d["n_docs_resolved"]


def test_null_calibration_matches_direct_call(run, corpora):
    out, _ = run
    table = pd.read_csv(out / "KRATOS_M5_B40_calibration_raw_normalized.csv")
    resolved, groups, cites, years = mp.resolved_arrays(corpora["Large A"], "_weight_numeric", "Year")
    direct = compare_null_designs(groups, cites, years, B=40, seed=20260831, stats=("HC", "P", "KJI"))
    row = table[(table.corpus == "Large A") & (table.scale == "raw") & (table.design == "bienio") & (table.stat == "KJI")].iloc[0]
    assert row["p_mc_lower"] == direct["biennium"]["KJI"]["p_mc_lower"]
    assert row["null_median"] == direct["biennium"]["KJI"]["null_median"]
    assert set(table["design"]) == {"global", "bienio", "anio"} and set(table["scale"]) == {"raw", "norm"}


def test_matched_size_matches_existing_sampler(corpora):
    frame = corpora["Large A"]
    ours = mp.matched_size_draws(frame, n=90, B=12, seed=20260832, weight_col="_weight_numeric")
    ref = ks.matched_size_sensitivity(frame, n=90, B=12, seed=20260832, weight_col="_weight_numeric")
    pd.testing.assert_frame_equal(ours[ref.columns], ref)


def test_metadata_sensitivity_matches_imputation_and_identity(run, corpora):
    out, _ = run
    meta = pd.read_csv(out / "KRATOS_metadata_resolution_sensitivity.csv").set_index("Corpus")
    child = ks.corpus_seed_sequences(list(corpora), 20260831)["Large B"]
    draws, _ = ks.stratified_gender_sensitivity(corpora["Large B"], B=25, seed=child, weight_col="_weight_numeric")
    assert meta.loc["Large B", "KJI_median"] == pytest.approx(draws["KJI"].median(), abs=1e-12)
    assert meta.loc["Large B", "seed_spawn_key"] == "(1,)"  # alphabetical: Large A, Large B, Small
    dec = pd.read_csv(out / "KRATOS_metadata_log_decomposition.csv")
    assert (dec["identity_max_abs_error"] < 1e-12).all()


def test_functional_form_and_group_components_are_consistent(run):
    out, _ = run
    groups = pd.read_csv(out / "KRATOS_group_components_primary.csv")
    form = pd.read_csv(out / "KRATOS_recognition_functional_form_sensitivity.csv").set_index("Corpus")
    for name, sub in groups.groupby("corpus"):
        p_log = float((sub["A_u"] * sub["S_log_u"]).mean())
        assert p_log == pytest.approx(form.loc[name, "P_log"], abs=1e-12)


def test_imf_taxonomy_uses_mapping(run, corpora):
    out, _ = run
    imf = pd.read_csv(out / "KRATOS_external_taxonomy_IMF2025_sensitivity.csv").set_index("corpus")
    # With ESP/USA/DEU = Advanced and BRA/IND/CHN = Emerging the taxonomy equals GN/GS here.
    primary = pd.read_csv(out / "derived_primary_metrics.csv").set_index("corpus")
    assert imf.loc["Small", "KJI"] == pytest.approx(primary.loc["Small", "KJI"], abs=1e-15)
    assert (imf["n_unmapped_country"] == 0).all()


def test_cli_writes_snapshot(tmp_path, corpora):
    paths = []
    for name, frame in corpora.items():
        path = tmp_path / f"{name.replace(' ', '_')}.csv"
        frame.to_csv(path, index=False)
        paths += ["--corpus", f"{name}={path}"]
    out = tmp_path / "out"
    mp.main(
        paths + ["--output-dir", str(out), "--design-corpus", "Small", "--B-null", "20", "--B-boot", "20",
                 "--B-impute", "10", "--B-matched", "10", "--B-post-hoc-boot", "20", "--M-design", "1", "--B-design", "5"]
    )
    snap = json.loads((out / "pipeline_snapshot.json").read_text())
    assert snap["parameters"]["seed"] == 20260831
    assert set(snap["inputs"]) == set(corpora)
    assert all(len(v["sha256"]) == 64 for v in snap["inputs"].values())
    assert snap["imf_taxonomy"] is None
    assert not (out / "KRATOS_external_taxonomy_IMF2025_sensitivity.csv").exists()

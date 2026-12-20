"""Tests for kratos_plots: figures build without error and display the expected values.

All inputs are synthetic and produced through the public kratos_core /
kratos_diagnostics functions, so the figures are checked against the same
outputs the application displays.
"""

import pandas as pd
import pytest

import kaleido
import numpy as np
from kaleido.errors import ChromeNotFoundError
from streamlit.testing.v1 import AppTest

from kratos_core import ALL_GROUPS, compute_citation_concentration, compute_kratos_fixed_g
from kratos_diagnostics import NULL_METRICS, permutation_null_resolved, summarise_permutation_null
from kratos_plots import (
    GENDER_PROXY_NOTE,
    NULL_BASELINE_NOTE,
    CELL_COLORS,
    CELL_LABELS,
    COMPONENTS,
    CORPUS_COLORS,
    component_comparison_figure,
    coverage_funnel_counts,
    coverage_funnel_figure,
    lorenz_figure,
    lorenz_points,
    null_distribution_figure,
    share_comparison_figure,
    static_export_available,
)


def _synthetic_corpus() -> pd.DataFrame:
    rows = []
    cites = {
        "female x Global North": [10, 4, 0],
        "female x Global South": [1],
        "male x Global North": [30, 12, 8, 5],
        "male x Global South": [2, 0],
    }
    for group, values in cites.items():
        for value in values:
            gender, region = group.split(" x ")
            rows.append({"group": group, "gender_category": gender, "region": region, "Cited by": value})
    rows.append({"group": "unknown x Global North", "gender_category": "unknown", "region": "Global North", "Cited by": 3})
    rows.append({"group": "female x unknown", "gender_category": "female", "region": "unknown", "Cited by": 7})
    return pd.DataFrame(rows)


@pytest.fixture()
def corpus() -> pd.DataFrame:
    return _synthetic_corpus()


def test_cell_palette_is_fixed_and_colourblind_safe():
    assert tuple(CELL_COLORS) == ALL_GROUPS
    assert len(set(CELL_COLORS.values())) == 4
    assert set(CELL_COLORS.values()) <= {
        "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000"
    }


def test_share_comparison_figure_values(corpus):
    table, _ = compute_kratos_fixed_g(corpus)
    fig = share_comparison_figure(table)

    doc_trace, cite_trace = fig.data
    assert list(doc_trace.x) == [CELL_LABELS[g] for g in ALL_GROUPS]
    expected = table.set_index("Group").reindex(ALL_GROUPS)
    assert list(doc_trace.y) == pytest.approx(expected["doc_share"].tolist())
    assert list(cite_trace.y) == pytest.approx(expected["citation_share"].tolist())
    assert list(doc_trace.marker.color) == [CELL_COLORS[g] for g in ALL_GROUPS]

    reference_lines = [shape for shape in fig.layout.shapes if shape.y0 == shape.y1]
    assert len(reference_lines) == 1
    assert reference_lines[0].y0 == pytest.approx(0.25)
    assert "justice" not in fig.layout.title.text.lower()


def test_share_comparison_figure_requires_core_columns():
    with pytest.raises(ValueError):
        share_comparison_figure(pd.DataFrame({"Group": ALL_GROUPS}))


def test_component_comparison_figure_values(corpus):
    summaries = []
    for name, frame in {"Corpus A": corpus, "Corpus B": corpus.iloc[:6]}.items():
        _, details = compute_kratos_fixed_g(frame)
        summaries.append({"Corpus": name, **{c: details[c] for c in COMPONENTS}})
    summaries = pd.DataFrame(summaries)

    fig = component_comparison_figure(summaries)
    assert [trace.name for trace in fig.data] == ["Corpus A", "Corpus B"]
    for trace, (_, row) in zip(fig.data, summaries.iterrows()):
        assert list(trace.y) == pytest.approx([row[c] for c in COMPONENTS])
        assert list(trace.x) == ["H′D", "H′C", "P", "KCDI", "KJI"]
    assert fig.data[0].marker.color == CORPUS_COLORS[0]
    assert not set(CORPUS_COLORS) & set(CELL_COLORS.values())
    assert "justice" not in fig.layout.title.text.lower()


def test_coverage_funnel_counts_and_figure(corpus):
    counts = coverage_funnel_counts(corpus)
    assert counts == {
        "total": 12,
        "g4": 10,
        "excluded_gender_only": 1,
        "excluded_geography_only": 1,
        "excluded_both": 0,
        "excluded_inconsistent_group": 0,
    }
    _, details = compute_kratos_fixed_g(corpus)
    assert counts["g4"] == details["n_docs_resolved"]

    fig = coverage_funnel_figure(counts)
    assert [trace.y[0] for trace in fig.data] == [
        "All documents", "G=4 analytical set", "Excluded", "Excluded", "Excluded"
    ]
    assert [trace.x[0] for trace in fig.data] == [12, 10, 1, 1, 0]
    assert fig.data[0].text[0] == "12 (100.0%)"
    assert fig.data[1].text[0] == "10 (83.3%)"
    assert fig.data[2].name.startswith("Gender proxy unresolved only")


def test_coverage_exclusions_sum_to_total_minus_g4():
    frame = pd.DataFrame(
        {
            "gender_category": ["female", "unknown", "male", "unknown", "male", "female", "unknown"],
            "region": ["Global North", "Global South", "unknown", "unknown", "Global South", "unknown", "unknown"],
        }
    )
    frame["group"] = frame["gender_category"] + " x " + frame["region"]
    frame.loc[4, "group"] = "stale label"  # pre-enriched file with an inconsistent group
    counts = coverage_funnel_counts(frame)
    excluded = sum(v for k, v in counts.items() if k.startswith("excluded_"))
    assert excluded == counts["total"] - counts["g4"]
    assert counts["excluded_both"] == 2
    assert counts["excluded_inconsistent_group"] == 1
    fig = coverage_funnel_figure(counts)
    assert sum(trace.x[0] for trace in fig.data[2:]) == counts["total"] - counts["g4"]


def test_coverage_funnel_figure_handles_empty_corpus():
    counts = coverage_funnel_counts(pd.DataFrame(columns=["group", "gender_category", "region"]))
    fig = coverage_funnel_figure(counts)
    assert [trace.x[0] for trace in fig.data] == [0, 0, 0, 0, 0]


def test_lorenz_points_reproduce_core_gini(corpus):
    weights = corpus["Cited by"]
    concentration = compute_citation_concentration(weights)
    x, y = lorenz_points(weights)
    assert x[0] == 0.0 and y[0] == 0.0
    assert x[-1] == pytest.approx(1.0) and y[-1] == pytest.approx(1.0)
    assert np.all(np.diff(y) >= 0)
    trapezoid_gini = 1.0 - 2.0 * float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2.0))
    assert trapezoid_gini == pytest.approx(concentration["Gini"])


def test_lorenz_figure_shows_core_values(corpus):
    weights = corpus["Cited by"]
    concentration = compute_citation_concentration(weights)
    fig = lorenz_figure(weights, concentration)

    names = [trace.name for trace in fig.data]
    assert names[:2] == ["Equal distribution", "Lorenz curve"]
    text = fig.layout.annotations[0].text
    assert f"Gini = {concentration['Gini']:.3f}" in text
    assert f"Top 10% citation share = {concentration['top10_share']:.1%}" in text

    marker = fig.data[2]
    n, n_top = concentration["n"], concentration["n_top"]
    assert marker.x[0] == pytest.approx(1.0 - n_top / n)
    assert marker.y[0] == pytest.approx(1.0 - concentration["top10_share"])
    x, y = lorenz_points(weights)
    assert np.interp(marker.x[0], x, y) == pytest.approx(marker.y[0])


def test_lorenz_figure_handles_zero_citations():
    weights = [0, 0, 0]
    fig = lorenz_figure(weights, compute_citation_concentration(weights))
    assert list(fig.data[1].y) == pytest.approx([0.0, 1 / 3, 2 / 3, 1.0])


@pytest.mark.parametrize("metric", NULL_METRICS)
def test_null_distribution_figure_values(corpus, metric):
    observed, draws = permutation_null_resolved(corpus, B=300, seed=7)
    summary = summarise_permutation_null(observed, draws)
    row = summary.set_index("metric").loc[metric]

    fig = null_distribution_figure(draws, summary, metric)
    (hist,) = fig.data
    assert list(hist.x) == pytest.approx(draws[metric].tolist())

    shapes = {shape.name: shape for shape in fig.layout.shapes}
    assert shapes["observed"].x0 == pytest.approx(row["observed"])
    assert shapes["null_median"].x0 == pytest.approx(row["null_median"])
    assert shapes["null_range"].x0 == pytest.approx(row["null_p025"])
    assert shapes["null_range"].x1 == pytest.approx(row["null_p975"])
    summary_text = fig.layout.annotations[0].text
    assert f"Observed = {row['observed']:.3f}" in summary_text
    assert f"[{row['null_p025']:.3f}, {row['null_p975']:.3f}]" in summary_text
    assert "justice" not in fig.layout.title.text.lower()


def test_null_distribution_figure_rejects_unknown_metric(corpus):
    observed, draws = permutation_null_resolved(corpus, B=50, seed=7)
    summary = summarise_permutation_null(observed, draws)
    with pytest.raises(ValueError):
        null_distribution_figure(draws, summary, "H_D_prime")


def _footnote(fig) -> str:
    notes = [a.text for a in fig.layout.annotations if a.name == "footnote"]
    assert len(notes) == 1
    return notes[0]


def test_every_figure_states_gender_is_a_proxy(corpus):
    table, details = compute_kratos_fixed_g(corpus)
    summaries = pd.DataFrame([{"Corpus": "A", **{c: details[c] for c in COMPONENTS}}])
    weights = corpus["Cited by"]
    observed, draws = permutation_null_resolved(corpus, B=50, seed=1)
    summary = summarise_permutation_null(observed, draws)
    figures = [
        share_comparison_figure(table),
        component_comparison_figure(summaries),
        coverage_funnel_figure(coverage_funnel_counts(corpus)),
        lorenz_figure(weights, compute_citation_concentration(weights)),
        *(null_distribution_figure(draws, summary, m) for m in NULL_METRICS),
    ]
    for fig in figures:
        assert GENDER_PROXY_NOTE in _footnote(fig)


def test_null_figures_state_baseline_is_not_a_confidence_interval(corpus):
    observed, draws = permutation_null_resolved(corpus, B=50, seed=1)
    summary = summarise_permutation_null(observed, draws)
    for metric in NULL_METRICS:
        note = _footnote(null_distribution_figure(draws, summary, metric))
        assert "Conditional diagnostic baseline, not a confidence interval" in note
        assert NULL_BASELINE_NOTE in note


@pytest.fixture()
def kaleido_without_chrome(monkeypatch):
    """Simulate kaleido failing to find Chrome, as on a server without a browser."""

    def no_chrome(*args, **kwargs):
        raise ChromeNotFoundError("Chrome not found (simulated)")

    monkeypatch.setattr(kaleido, "calc_fig_sync", no_chrome)


def test_static_export_unavailable_without_chrome(kaleido_without_chrome):
    assert static_export_available() is False


def _render_one_figure():
    import pandas as pd

    import app
    from kratos_core import compute_kratos_fixed_g
    from kratos_plots import share_comparison_figure

    app._static_export_available.clear()
    frame = pd.DataFrame({"group": ["female x Global North", "male x Global South"], "Cited by": [3, 1]})
    table, _ = compute_kratos_fixed_g(frame)
    app._render_figure(share_comparison_figure(table), stem="test", key="test")
    app._static_export_available.clear()


def test_render_figure_shows_info_instead_of_failing_without_chrome(kaleido_without_chrome):
    at = AppTest.from_function(_render_one_figure, default_timeout=30).run()
    assert not at.exception
    assert len(at.info) == 1
    assert "camera icon" in at.info[0].value
    assert len(at.get("download_button")) == 0

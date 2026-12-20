"""Pure plotting helpers for KRATOS.

Every public ``*_figure`` function takes outputs that ``kratos_core`` or
``kratos_diagnostics`` already expose (data frames or dicts) and returns a
``plotly.graph_objects.Figure``. No metric is defined or recomputed here: the
figures only display quantities produced by the measurement modules.

Visual conventions
------------------
* The four substantive G=4 cells always use the same colour-blind-safe colours
  (Okabe-Ito palette) across the whole application.
* Labels are in English and descriptive. Titles describe what is plotted and do
  not suggest that a value measures epistemic justice (see README,
  "Interpretation").
"""

from __future__ import annotations

from typing import Dict, Iterable, Mapping, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from kratos_core import (
    ALL_GROUPS,
    G,
    SUBSTANTIVE_GENDER_STATES,
    SUBSTANTIVE_REGION_STATES,
)

# Okabe-Ito colours, fixed per substantive cell for the whole application.
CELL_COLORS: Dict[str, str] = {
    "female x Global North": "#0072B2",  # blue
    "female x Global South": "#E69F00",  # orange
    "male x Global North": "#009E73",  # bluish green
    "male x Global South": "#CC79A7",  # reddish purple
}
CELL_LABELS: Dict[str, str] = {
    "female x Global North": "Female × Global North",
    "female x Global South": "Female × Global South",
    "male x Global North": "Male × Global North",
    "male x Global South": "Male × Global South",
}
assert tuple(CELL_COLORS) == ALL_GROUPS, "Cell palette must follow ALL_GROUPS order"

# Corpus colours (Paul Tol "muted"), deliberately disjoint from the cell palette
# so that a corpus is never confused with a G=4 cell.
CORPUS_COLORS = (
    "#332288", "#88CCEE", "#117733", "#DDCC77", "#882255", "#44AA99", "#999933", "#AA4499",
)
COMPONENTS = ("H_D_prime", "H_C_prime", "P", "KCDI", "KJI")
COMPONENT_LABELS: Dict[str, str] = {
    "H_D_prime": "H′D",
    "H_C_prime": "H′C",
    "P": "P",
    "KCDI": "KCDI",
    "KJI": "KJI",
}

NEUTRAL_COLOR = "#7F7F7F"
REFERENCE_COLOR = "#000000"
FONT_FAMILY = "Arial, Helvetica, sans-serif"


def _base_layout(fig: go.Figure, *, title: str, height: int = 420) -> go.Figure:
    fig.update_layout(
        title={"text": title, "x": 0.01, "xanchor": "left", "xref": "container"},
        template="plotly_white",
        font={"family": FONT_FAMILY, "size": 13},
        height=height,
        margin={"l": 60, "r": 30, "t": 70, "b": 60},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.0, "xanchor": "right", "x": 1.0},
    )
    return fig


def share_comparison_figure(group_table: pd.DataFrame) -> go.Figure:
    """Document shares (p_u) against citation shares (s_u) for the four G=4 cells.

    ``group_table`` is the first output of ``kratos_core.compute_kratos_fixed_g``
    and must contain ``Group``, ``doc_share`` and ``citation_share``. Solid bars
    show p_u, hatched bars show s_u; the dashed line marks the 1/G = 1/4 reference.
    """
    required = {"Group", "doc_share", "citation_share"}
    missing = required - set(group_table.columns)
    if missing:
        raise ValueError(f"group_table is missing columns: {sorted(missing)}")

    table = group_table.set_index("Group").reindex(ALL_GROUPS)
    labels = [CELL_LABELS[group] for group in ALL_GROUPS]
    colors = [CELL_COLORS[group] for group in ALL_GROUPS]
    doc_share = table["doc_share"].fillna(0.0).astype(float).tolist()
    citation_share = table["citation_share"].fillna(0.0).astype(float).tolist()

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Document share (p_u)",
            x=labels,
            y=doc_share,
            marker={"color": colors, "line": {"color": colors, "width": 1.5}},
            text=[f"{value:.1%}" for value in doc_share],
            textposition="outside",
            hovertemplate="%{x}<br>Document share: %{y:.2%}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Citation share (s_u)",
            x=labels,
            y=citation_share,
            marker={
                "color": "white",
                "line": {"color": colors, "width": 1.5},
                "pattern": {"shape": "/", "fgcolor": colors, "solidity": 0.45},
            },
            text=[f"{value:.1%}" for value in citation_share],
            textposition="outside",
            hovertemplate="%{x}<br>Citation share: %{y:.2%}<extra></extra>",
        )
    )
    reference = 1.0 / G
    fig.add_hline(
        y=reference,
        line={"color": REFERENCE_COLOR, "dash": "dash", "width": 1.5},
        annotation_text=f"Reference 1/{G}",
        annotation_position="top right",
        name="reference_1_over_G",
    )
    top = max(doc_share + citation_share + [reference])
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08)
    fig.update_yaxes(title="Share of resolved set", tickformat=".0%", range=[0, min(1.0, top * 1.2 + 0.02)])
    fig.update_xaxes(title="G=4 cell (first author)")
    return _base_layout(fig, title="Document and citation shares by G=4 cell")


def component_comparison_figure(summaries: pd.DataFrame) -> go.Figure:
    """Compare H′D, H′C, P, KCDI and KJI across loaded corpora.

    ``summaries`` holds one row per corpus with a ``Corpus`` column and the
    component columns taken from ``compute_kratos_fixed_g`` details (as built by
    ``app._summary_record``). One bar group per component, one colour per corpus.
    """
    required = {"Corpus", *COMPONENTS}
    missing = required - set(summaries.columns)
    if missing:
        raise ValueError(f"summaries is missing columns: {sorted(missing)}")

    labels = [COMPONENT_LABELS[c] for c in COMPONENTS]
    fig = go.Figure()
    for i, (_, row) in enumerate(summaries.iterrows()):
        values = [float(row[c]) for c in COMPONENTS]
        color = CORPUS_COLORS[i % len(CORPUS_COLORS)]
        fig.add_trace(
            go.Bar(
                name=str(row["Corpus"]),
                x=labels,
                y=values,
                marker={"color": color},
                text=[f"{value:.3f}" for value in values],
                textposition="outside",
                hovertemplate=f"{row['Corpus']}<br>%{{x}} = %{{y:.4f}}<extra></extra>",
            )
        )
    fig.update_layout(barmode="group", bargap=0.2, bargroupgap=0.05)
    fig.update_yaxes(title="Value (0–1)", range=[0, 1.1], dtick=0.2)
    fig.update_xaxes(title="Component")
    return _base_layout(fig, title="KRATOS components by corpus")


FUNNEL_STAGES = (
    ("total", "All documents"),
    ("gender_resolved", "Gender proxy resolved"),
    ("gender_and_geography_resolved", "Gender proxy and geography resolved"),
    ("g4", "G=4 analytical set"),
)


def coverage_funnel_counts(
    enriched: pd.DataFrame,
    *,
    group_col: str = "group",
    gender_col: str = "gender_category",
    region_col: str = "region",
) -> Dict[str, int]:
    """Count records at each nested coverage stage of an enriched corpus.

    ``enriched`` is the record-level output of the demographic layer
    (``kratos_core.enrich_first_author_metadata`` or a KRATOS audit CSV). The
    gender proxy stage keeps female/male; the geography stage additionally keeps
    Global North/South; the last stage counts rows whose ``group`` is one of the
    four substantive cells, i.e. the set that enters ``compute_kratos_fixed_g``.
    With freshly enriched data the last two stages coincide by construction.
    """
    missing = {group_col, gender_col, region_col} - set(enriched.columns)
    if missing:
        raise ValueError(f"enriched is missing columns: {sorted(missing)}")
    gender_ok = enriched[gender_col].isin(SUBSTANTIVE_GENDER_STATES)
    region_ok = enriched[region_col].isin(SUBSTANTIVE_REGION_STATES)
    return {
        "total": int(len(enriched)),
        "gender_resolved": int(gender_ok.sum()),
        "gender_and_geography_resolved": int((gender_ok & region_ok).sum()),
        "g4": int(enriched[group_col].isin(ALL_GROUPS).sum()),
    }


def coverage_funnel_figure(counts: Mapping[str, int]) -> go.Figure:
    """Coverage funnel: total -> gender proxy resolved -> geography resolved -> G=4."""
    missing = {key for key, _ in FUNNEL_STAGES} - set(counts)
    if missing:
        raise ValueError(f"counts is missing stages: {sorted(missing)}")
    values = [int(counts[key]) for key, _ in FUNNEL_STAGES]
    total = values[0]
    text = [
        f"{value:,} ({value / total:.1%})" if total else f"{value:,}" for value in values
    ]
    fig = go.Figure(
        go.Funnel(
            y=[label for _, label in FUNNEL_STAGES],
            x=values,
            text=text,
            textinfo="text",
            marker={"color": ["#4D4D4D", "#6E6E6E", "#8F8F8F", "#B0B0B0"]},
            connector={"line": {"color": NEUTRAL_COLOR, "width": 1}},
            hovertemplate="%{y}: %{x:,}<extra></extra>",
        )
    )
    fig.update_yaxes(title=None)
    return _base_layout(fig, title="Demographic metadata coverage", height=360)


def lorenz_points(weights: Iterable[object]) -> Tuple[np.ndarray, np.ndarray]:
    """Cumulative document share (x) and cumulative citation share (y), ascending.

    Uses the same cleaning as ``compute_citation_concentration`` (non-numeric -> 0,
    negatives clipped). The trapezoid area under these points reproduces that
    function's Gini exactly; this is only a display transformation.
    """
    values = pd.to_numeric(pd.Series(list(weights)), errors="coerce").fillna(0.0).clip(lower=0.0)
    sorted_values = np.sort(values.to_numpy(dtype=float))
    n = sorted_values.size
    total = float(sorted_values.sum())
    x = np.linspace(0.0, 1.0, n + 1)
    if n == 0 or total <= 0.0:
        return x, x.copy()
    y = np.concatenate([[0.0], np.cumsum(sorted_values) / total])
    return x, y


def lorenz_figure(weights: Iterable[object], concentration: Mapping[str, float]) -> go.Figure:
    """Lorenz curve of document citations with Gini and top-10% share annotated.

    ``concentration`` is the output of ``kratos_core.compute_citation_concentration``
    for the same ``weights``; its Gini, n_top and top10_share are displayed as is.
    """
    missing = {"n", "Gini", "top10_share"} - set(concentration)
    if missing:
        raise ValueError(f"concentration is missing keys: {sorted(missing)}")
    x, y = lorenz_points(weights)
    gini = float(concentration["Gini"])
    top10 = float(concentration["top10_share"])
    n = float(concentration["n"])
    n_top = float(concentration.get("n_top", 0.0))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0.0, 1.0],
            y=[0.0, 1.0],
            mode="lines",
            name="Equal distribution",
            line={"color": NEUTRAL_COLOR, "dash": "dash", "width": 1.5},
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines",
            name="Lorenz curve",
            line={"color": REFERENCE_COLOR, "width": 2.5, "shape": "linear"},
            fill="tonexty",
            fillcolor="rgba(127,127,127,0.15)",
            hovertemplate="Bottom %{x:.1%} of documents: %{y:.1%} of citations<extra></extra>",
        )
    )
    if n > 0 and n_top > 0:
        x_top = 1.0 - n_top / n
        y_top = 1.0 - top10
        fig.add_trace(
            go.Scatter(
                x=[x_top],
                y=[y_top],
                mode="markers",
                name="Top 10% of documents starts here",
                marker={"color": "#D55E00", "size": 10, "symbol": "diamond"},
                hovertemplate=f"Top {int(n_top):,} documents hold {top10:.1%} of citations<extra></extra>",
            )
        )
    fig.add_annotation(
        x=0.03,
        y=0.97,
        xref="paper",
        yref="paper",
        xanchor="left",
        yanchor="top",
        showarrow=False,
        align="left",
        text=f"Gini = {gini:.3f}<br>Top 10% citation share = {top10:.1%}",
        bgcolor="rgba(255,255,255,0.85)",
        bordercolor=NEUTRAL_COLOR,
        borderwidth=1,
        name="concentration_summary",
    )
    fig.update_xaxes(title="Cumulative share of documents (ascending citations)", tickformat=".0%", range=[0, 1], constrain="domain")
    fig.update_yaxes(title="Cumulative share of citations", tickformat=".0%", range=[0, 1])
    return _base_layout(fig, title="Citation concentration (Lorenz curve)", height=460)


NULL_METRIC_LABELS: Dict[str, str] = {
    "H_C_prime": "H′C",
    "KCDI": "KCDI",
    "P": "P",
    "KJI": "KJI",
}


def null_distribution_figure(
    draws: pd.DataFrame, summary: pd.DataFrame, metric: str, *, nbins: int = 60
) -> go.Figure:
    """Histogram of one metric's permutation null with the observed value and 2.5–97.5% range.

    ``draws`` and ``summary`` are the outputs of
    ``kratos_diagnostics.permutation_null_resolved`` and
    ``kratos_diagnostics.summarise_permutation_null``; observed, null_p025,
    null_p975 and null_median are read from the summary row of ``metric``.
    """
    if metric not in draws.columns:
        raise ValueError(f"draws has no column {metric!r}")
    rows = summary.loc[summary["metric"] == metric]
    if rows.empty:
        raise ValueError(f"summary has no row for metric {metric!r}")
    row = rows.iloc[0]
    observed = float(row["observed"])
    p025 = float(row["null_p025"])
    p975 = float(row["null_p975"])
    median = float(row["null_median"])
    label = NULL_METRIC_LABELS.get(metric, metric)
    values = pd.to_numeric(draws[metric], errors="coerce").dropna()

    fig = go.Figure()
    fig.add_vrect(
        x0=p025,
        x1=p975,
        fillcolor="rgba(127,127,127,0.18)",
        line_width=0,
        layer="below",
        name="null_range",
    )
    fig.add_trace(
        go.Histogram(
            x=values,
            nbinsx=nbins,
            name=f"Permutation null (B={len(values):,})",
            marker={"color": "#56B4E9", "line": {"color": "white", "width": 0.5}},
            hovertemplate=f"{label}: %{{x}}<br>Draws: %{{y}}<extra></extra>",
        )
    )
    fig.add_vline(
        x=median,
        line={"color": NEUTRAL_COLOR, "dash": "dot", "width": 1.5},
        name="null_median",
    )
    fig.add_vline(
        x=observed,
        line={"color": "#D55E00", "width": 3},
        name="observed",
    )
    fig.add_annotation(
        x=0.0,
        y=1.02,
        xref="paper",
        yref="paper",
        xanchor="left",
        yanchor="bottom",
        showarrow=False,
        align="left",
        text=(
            f"<span style='color:#D55E00'>━</span> Observed = {observed:.3f}   "
            f"┆ Null median = {median:.3f}<br>"
            f"<span style='color:#999999'>█</span> Null 2.5–97.5% = [{p025:.3f}, {p975:.3f}]"
        ),
        name="null_summary",
    )
    lo = min(float(values.min()) if not values.empty else observed, observed, p025)
    hi = max(float(values.max()) if not values.empty else observed, observed, p975)
    pad = (hi - lo) * 0.08 or 0.01
    fig.update_xaxes(title=label, range=[lo - pad, hi + pad])
    fig.update_yaxes(title="Permutation draws")
    _base_layout(fig, title=f"Permutation null distribution: {label}", height=360)
    fig.update_layout(showlegend=False, bargap=0.02, margin={"t": 100})
    return fig


def figure_to_bytes(fig: go.Figure, fmt: str) -> bytes:
    """Export a figure as PNG or SVG through kaleido (requires a Chrome/Chromium binary)."""
    fmt = fmt.lower()
    if fmt not in {"png", "svg"}:
        raise ValueError("fmt must be 'png' or 'svg'")
    width = int(fig.layout.width or 1000)
    height = int(fig.layout.height or 500)
    return fig.to_image(format=fmt, width=width, height=height, scale=2 if fmt == "png" else 1)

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

from typing import Dict, Mapping

import pandas as pd
import plotly.graph_objects as go

from kratos_core import ALL_GROUPS, G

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
        title={"text": title, "x": 0.0, "xanchor": "left"},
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
        annotation_position="top left",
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


def figure_to_bytes(fig: go.Figure, fmt: str) -> bytes:
    """Export a figure as PNG or SVG through kaleido (requires a Chrome/Chromium binary)."""
    fmt = fmt.lower()
    if fmt not in {"png", "svg"}:
        raise ValueError("fmt must be 'png' or 'svg'")
    width = int(fig.layout.width or 1000)
    height = int(fig.layout.height or 500)
    return fig.to_image(format=fmt, width=width, height=height, scale=2 if fmt == "png" else 1)

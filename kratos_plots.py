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

from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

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

GENDER_PROXY_NOTE = "Gender is a metadata-derived proxy, not self-identified gender."
NULL_BASELINE_NOTE = "Conditional diagnostic baseline, not a confidence interval."
SENSITIVITY_NOTE = "Exploratory sensitivity analysis; gender is a metadata-derived proxy."
PRIMARY_COLOR = "#D55E00"  # vermillion: highlights the primary specification / observed value

NEUTRAL_COLOR = "#7F7F7F"
REFERENCE_COLOR = "#000000"
FONT_FAMILY = "Arial, Helvetica, sans-serif"


def _base_layout(
    fig: go.Figure,
    *,
    title: str,
    height: int = 420,
    notes: Sequence[str] = (GENDER_PROXY_NOTE,),
) -> go.Figure:
    """Shared style; ``notes`` are printed as a footnote under the x-axis title."""
    footnote_px = 18 * len(notes)
    fig.update_layout(
        title={"text": title, "x": 0.01, "xanchor": "left", "xref": "container"},
        template="plotly_white",
        font={"family": FONT_FAMILY, "size": 13},
        height=height + footnote_px,
        margin={"l": 60, "r": 30, "t": 70, "b": 60 + footnote_px},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.0, "xanchor": "right", "x": 1.0},
    )
    if notes:
        fig.add_annotation(
            x=0.0,
            y=0.0,
            xref="paper",
            yref="paper",
            xanchor="left",
            yanchor="top",
            yshift=-58,
            showarrow=False,
            align="left",
            font={"size": 11, "color": "#555555"},
            text="<br>".join(f"Note: {note}" for note in notes),
            name="footnote",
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
    fig.update_xaxes(title="G=4 cell (first author: gender proxy × region)")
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


EXCLUSION_REASONS = (
    ("excluded_gender_only", "Gender proxy unresolved only"),
    ("excluded_geography_only", "Geography unresolved only"),
    ("excluded_both", "Both unresolved"),
)
# Only possible for pre-enriched audit files whose ``group`` disagrees with
# gender_category/region; shown only when non-zero.
EXCLUSION_OTHER = ("excluded_inconsistent_group", "Inconsistent group label")
EXCLUSION_COLORS = ("#5A5A5A", "#9A9A9A", "#C8C8C8", "#E2E2E2")


def coverage_funnel_counts(
    enriched: pd.DataFrame,
    *,
    group_col: str = "group",
    gender_col: str = "gender_category",
    region_col: str = "region",
) -> Dict[str, int]:
    """Count all documents, the G=4 analytical set and the reason for each exclusion.

    ``enriched`` is the record-level output of the demographic layer
    (``kratos_core.enrich_first_author_metadata`` or a KRATOS audit CSV). The G=4
    set is the rows whose ``group`` is one of the four substantive cells, i.e. the
    set that enters ``compute_kratos_fixed_g``. Every excluded row is assigned to
    exactly one reason, so the exclusion counts sum to ``total - g4``.
    """
    missing = {group_col, gender_col, region_col} - set(enriched.columns)
    if missing:
        raise ValueError(f"enriched is missing columns: {sorted(missing)}")
    in_g4 = enriched[group_col].isin(ALL_GROUPS)
    gender_ok = enriched[gender_col].isin(SUBSTANTIVE_GENDER_STATES)
    region_ok = enriched[region_col].isin(SUBSTANTIVE_REGION_STATES)
    excluded = ~in_g4
    return {
        "total": int(len(enriched)),
        "g4": int(in_g4.sum()),
        "excluded_gender_only": int((excluded & ~gender_ok & region_ok).sum()),
        "excluded_geography_only": int((excluded & gender_ok & ~region_ok).sum()),
        "excluded_both": int((excluded & ~gender_ok & ~region_ok).sum()),
        "excluded_inconsistent_group": int((excluded & gender_ok & region_ok).sum()),
    }


def coverage_funnel_figure(counts: Mapping[str, int]) -> go.Figure:
    """Coverage: all documents -> G=4 analytical set, with excluded rows by reason.

    The first two bars show the documents entering the analysis; the third bar
    stacks the excluded documents by reason (gender proxy unresolved only,
    geography unresolved only, both unresolved).
    """
    required = {"total", "g4"} | {key for key, _ in EXCLUSION_REASONS}
    missing = required - set(counts)
    if missing:
        raise ValueError(f"counts is missing keys: {sorted(missing)}")
    total = int(counts["total"])

    def label(value: int) -> str:
        return f"{value:,} ({value / total:.1%})" if total else f"{value:,}"

    rows = ["All documents", "G=4 analytical set", "Excluded"]
    fig = go.Figure()
    for row, key, color in ((rows[0], "total", "#3C3C3C"), (rows[1], "g4", "#3C3C3C")):
        value = int(counts[key])
        fig.add_trace(
            go.Bar(
                y=[row],
                x=[value],
                orientation="h",
                name=row,
                marker={"color": color},
                text=[label(value)],
                textposition="auto",
                showlegend=False,
                hovertemplate=f"{row}: %{{x:,}}<extra></extra>",
            )
        )
    reasons = list(EXCLUSION_REASONS)
    if int(counts.get(EXCLUSION_OTHER[0], 0)) > 0:
        reasons.append(EXCLUSION_OTHER)
    for (key, reason), color in zip(reasons, EXCLUSION_COLORS):
        value = int(counts[key])
        fig.add_trace(
            go.Bar(
                y=[rows[2]],
                x=[value],
                orientation="h",
                name=f"{reason}: {label(value)}",
                marker={"color": color, "line": {"color": "white", "width": 1}},
                hovertemplate=f"Excluded — {reason}: %{{x:,}}<extra></extra>",
            )
        )
    excluded_total = total - int(counts["g4"])
    fig.add_annotation(
        x=excluded_total,
        y=rows[2],
        xanchor="left",
        xshift=6,
        showarrow=False,
        text=f"{label(excluded_total)} excluded",
        name="excluded_total",
    )
    fig.update_layout(barmode="stack", bargap=0.35, legend={"traceorder": "normal"})
    fig.update_yaxes(categoryorder="array", categoryarray=rows[::-1], title=None)
    fig.update_xaxes(title="Documents", rangemode="tozero")
    return _base_layout(fig, title="Demographic metadata coverage", height=380)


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
    _base_layout(
        fig,
        title=f"Permutation null distribution: {label}",
        height=360,
        notes=(NULL_BASELINE_NOTE, GENDER_PROXY_NOTE),
    )
    fig.update_layout(showlegend=False, bargap=0.02, margin={"t": 100})
    return fig


def lambda_sensitivity_figure(table: pd.DataFrame, *, primary_lambda: float = 0.5) -> go.Figure:
    """KCDI and KJI against lambda, one line per corpus, primary lambda marked.

    ``table`` is ``kratos_sensitivity.lambda_sensitivity`` output (columns corpus,
    lambda, KCDI, KJI).
    """
    missing = {"corpus", "lambda", "KCDI", "KJI"} - set(table.columns)
    if missing:
        raise ValueError(f"table is missing columns: {sorted(missing)}")
    fig = make_subplots(rows=1, cols=2, subplot_titles=("KCDI", "KJI"), horizontal_spacing=0.1)
    for i, (name, sub) in enumerate(table.groupby("corpus", sort=False)):
        sub = sub.sort_values("lambda")
        color = CORPUS_COLORS[i % len(CORPUS_COLORS)]
        for col, metric in ((1, "KCDI"), (2, "KJI")):
            fig.add_trace(
                go.Scatter(
                    x=sub["lambda"],
                    y=sub[metric],
                    mode="lines+markers",
                    name=str(name),
                    legendgroup=str(name),
                    showlegend=col == 1,
                    line={"color": color, "width": 2},
                    marker={"size": 6},
                    hovertemplate=f"{name}<br>λ = %{{x:.1f}}<br>{metric} = %{{y:.4f}}<extra></extra>",
                ),
                row=1,
                col=col,
            )
    for col in (1, 2):
        fig.add_vline(
            x=primary_lambda,
            line={"color": PRIMARY_COLOR, "dash": "dash", "width": 1.5},
            row=1,
            col=col,
            name="primary_lambda",
        )
    fig.add_annotation(
        x=primary_lambda, y=0.02, xref="x", yref="paper", xanchor="left", yanchor="bottom", xshift=4,
        text=f"Primary λ = {primary_lambda:g}", showarrow=False,
        font={"color": PRIMARY_COLOR, "size": 12}, name="primary_label",
    )
    fig.update_xaxes(title="λ (weight of H′D in KCDI)", range=[-0.03, 1.03], dtick=0.1)
    fig.update_yaxes(title="Value", range=[0, 1.05], col=1)
    fig.update_yaxes(range=[0, 1.05], col=2)
    _base_layout(fig, title="Sensitivity of KCDI and KJI to λ", height=450, notes=(SENSITIVITY_NOTE,))
    fig.update_layout(margin={"t": 120}, legend={"y": 1.14})
    return fig


def imputation_distribution_figure(
    draws: pd.DataFrame,
    summary: pd.DataFrame,
    *,
    share_ranking_changed: Optional[float] = None,
) -> go.Figure:
    """Observed KJI against its distribution under stratified gender imputation.

    ``draws`` and ``summary`` come from ``kratos_sensitivity.imputation_sensitivity``;
    ``share_ranking_changed`` from ``ranking_stability_under_imputation``. One box
    per corpus (B imputed draws) with the observed exclusion value as a diamond.
    """
    if {"corpus", "KJI"} - set(draws.columns) or {"corpus", "observed_KJI"} - set(summary.columns):
        raise ValueError("draws/summary are missing corpus/KJI columns")
    fig = go.Figure()
    names = list(summary["corpus"])
    for i, name in enumerate(names):
        color = CORPUS_COLORS[i % len(CORPUS_COLORS)]
        values = draws.loc[draws["corpus"] == name, "KJI"]
        fig.add_trace(
            go.Box(
                x=[str(name)] * len(values),
                y=values,
                name=str(name),
                legendgroup="imputed",
                showlegend=i == 0,
                boxpoints=False,
                fillcolor=color,
                opacity=0.55,
                line={"color": color},
                hovertemplate=f"{name}<br>Imputed KJI: %{{y:.4f}}<extra></extra>",
            )
        )
    fig.update_traces(selector={"type": "box"}, name="KJI with imputation (B draws)")
    fig.add_trace(
        go.Scatter(
            x=[str(n) for n in names],
            y=summary["observed_KJI"],
            mode="markers",
            name="Observed KJI (unresolved excluded)",
            marker={"color": PRIMARY_COLOR, "symbol": "diamond", "size": 13, "line": {"color": "white", "width": 1}},
            hovertemplate="%{x}<br>Observed KJI: %{y:.4f}<extra></extra>",
        )
    )
    if share_ranking_changed is not None:
        n_draws = int(draws.groupby("corpus").size().min()) if not draws.empty else 0
        fig.add_annotation(
            x=0.0, y=1.0, xref="paper", yref="paper", xanchor="left", yanchor="bottom",
            yshift=6, showarrow=False, align="left",
            text=(
                f"Cross-corpus KJI ordering differs from the observed ordering in "
                f"{share_ranking_changed:.1%} of {n_draws:,} imputed draws"
            ),
            name="ranking_change",
        )
    fig.update_yaxes(title="KJI", rangemode="tozero")
    fig.update_xaxes(title="Corpus")
    _base_layout(fig, title="Unresolved gender proxy: observed vs imputed KJI", height=450, notes=(SENSITIVITY_NOTE,))
    fig.update_layout(margin={"t": 130}, legend={"y": 1.1})
    return fig


POST_HOC_NOTE = "Post hoc analyses (amendment 2026-12-20b), added after viewing real-data results."
BOUNDS_NOTE = (
    "Bounds: KJI after assigning unresolved gender (outer bound); "
    "observed KJI: resolved set only, a different estimand."
)


def imputation_bounds_figure(
    draws: pd.DataFrame,
    summary: pd.DataFrame,
    *,
    bootstrap: Optional[pd.DataFrame] = None,
    bounds: Optional[pd.DataFrame] = None,
    share_ranking_changed: Optional[float] = None,
) -> go.Figure:
    """Observed KJI (with bootstrap 95% CI) vs imputed KJI and Manski-type bounds.

    Per corpus, left to right: observed KJI on the resolved set with its bootstrap
    interval, the box of B imputed draws, and the outer bounds over all assignments
    of unresolved gender with the 4 region-level corners. Post hoc (amendment
    2026-12-20b).
    """
    if {"corpus", "KJI"} - set(draws.columns) or {"corpus", "observed_KJI"} - set(summary.columns):
        raise ValueError("draws/summary are missing corpus/KJI columns")
    names = [str(n) for n in summary["corpus"]]
    fig = go.Figure()
    for i, name in enumerate(names):
        color = CORPUS_COLORS[i % len(CORPUS_COLORS)]
        values = draws.loc[draws["corpus"].astype(str) == name, "KJI"]
        fig.add_trace(
            go.Box(
                x=[i] * len(values), y=values, name="KJI with imputation (B draws)", legendgroup="imputed",
                showlegend=i == 0, boxpoints=False, fillcolor=color, opacity=0.55, line={"color": color},
                width=0.22, hovertemplate=f"{name}<br>Imputed KJI: %{{y:.4f}}<extra></extra>",
            )
        )
    observed = summary.set_index(summary["corpus"].astype(str))["observed_KJI"]
    error = None
    if bootstrap is not None:
        b = bootstrap.set_index(bootstrap["corpus"].astype(str)).reindex(names)
        error = {
            "type": "data", "symmetric": False,
            "array": (b["ci95_high_KJI"] - observed.reindex(names)).tolist(),
            "arrayminus": (observed.reindex(names) - b["ci95_low_KJI"]).tolist(),
            "color": PRIMARY_COLOR, "thickness": 1.6, "width": 6,
        }
    fig.add_trace(
        go.Scatter(
            x=[i - 0.3 for i in range(len(names))], y=observed.reindex(names), mode="markers",
            name="Observed KJI, resolved set" + (" (bootstrap 95% CI)" if bootstrap is not None else ""),
            marker={"color": PRIMARY_COLOR, "symbol": "diamond", "size": 12, "line": {"color": "white", "width": 1}},
            error_y=error, customdata=names,
            hovertemplate="%{customdata}<br>Observed KJI: %{y:.4f}<extra></extra>",
        )
    )
    if bounds is not None:
        bd = bounds.set_index(bounds["corpus"].astype(str)).reindex(names)
        xs = [i + 0.3 for i in range(len(names))]
        mid = (bd["KJI_lower"] + bd["KJI_upper"]) / 2
        fig.add_trace(
            go.Scatter(
                x=xs, y=mid, mode="markers", name="Bounds over assignments (outer)",
                marker={"color": "#3C3C3C", "symbol": "line-ns-open", "size": 12, "line": {"width": 3}},
                error_y={
                    "type": "data", "symmetric": False, "array": (bd["KJI_upper"] - mid).tolist(),
                    "arrayminus": (mid - bd["KJI_lower"]).tolist(), "color": "#3C3C3C", "thickness": 3, "width": 8,
                },
                customdata=np.stack([bd["KJI_lower"], bd["KJI_upper"]], axis=-1), text=names,
                hovertemplate="%{text}<br>Bounds: [%{customdata[0]:.4f}, %{customdata[1]:.4f}]<extra></extra>",
            )
        )
        corner_cols = [c for c in bd.columns if c.startswith("corner_KJI_")]
        cx, cy, ct = [], [], []
        for x, name in zip(xs, names):
            for col in corner_cols:
                cx.append(x)
                cy.append(float(bd.loc[name, col]))
                ct.append(f"{name}<br>{col.replace('corner_KJI_', '').replace('_', ' ')}")
        fig.add_trace(
            go.Scatter(
                x=cx, y=cy, mode="markers", name="Region-level corners (all female / all male)",
                marker={"color": "white", "symbol": "x-thin", "size": 9, "line": {"color": "#3C3C3C", "width": 1.5}},
                text=ct, hovertemplate="%{text}<br>KJI: %{y:.4f}<extra></extra>",
            )
        )
    if share_ranking_changed is not None:
        n_draws = int(draws.groupby("corpus").size().min()) if not draws.empty else 0
        fig.add_annotation(
            x=0.0, y=1.0, xref="paper", yref="paper", xanchor="left", yanchor="bottom", yshift=6,
            showarrow=False, align="left", name="ranking_change",
            text=(
                f"Cross-corpus KJI ordering differs from the observed ordering in "
                f"{share_ranking_changed:.1%} of {n_draws:,} imputed draws"
            ),
        )
    fig.update_yaxes(title="KJI", rangemode="tozero")
    fig.update_xaxes(title="Corpus", tickvals=list(range(len(names))), ticktext=names, range=[-0.6, len(names) - 0.4])
    notes = (BOUNDS_NOTE, POST_HOC_NOTE, SENSITIVITY_NOTE) if (bounds is not None or bootstrap is not None) else (SENSITIVITY_NOTE,)
    _base_layout(fig, title="Unresolved gender proxy: observed, imputed and bounded KJI", height=540, notes=notes)
    fig.update_layout(
        margin={"t": 110, "r": 300},
        legend={"orientation": "v", "x": 1.02, "xanchor": "left", "y": 1.0, "yanchor": "top", "font": {"size": 11}},
    )
    return fig


POST_HOC_WINDOW_WEIGHTING = "year-normalised, 3-yr windows (post hoc)"  # = kratos_sensitivity.WINDOW_WEIGHTING

SPEC_OPTION_ROWS = (
    ("lambda", 0.25, "λ = 0.25"),
    ("lambda", 0.5, "λ = 0.5"),
    ("lambda", 0.75, "λ = 0.75"),
    ("unresolved", "exclude", "Unresolved: exclude"),
    ("unresolved", "impute", "Unresolved: impute"),
    ("weighting", "raw citations", "Weights: raw citations"),
    ("weighting", "year-normalised", "Weights: year-normalised"),
)


def specification_curve_figure(spec_table: pd.DataFrame, *, corpus: Optional[str] = None) -> go.Figure:
    """Specification curve: KJI per specification, sorted, primary highlighted.

    ``spec_table`` is ``kratos_sensitivity.specification_curve`` output for one
    corpus. The upper panel shows KJI (imputed specifications with their
    2.5-97.5% range over draws); the lower panel marks the options of each
    specification. Unavailable specifications are listed in a note.
    """
    required = {"specification", "lambda", "unresolved", "weighting", "available", "KJI", "KJI_p025", "KJI_p975", "is_primary"}
    missing = required - set(spec_table.columns)
    if missing:
        raise ValueError(f"spec_table is missing columns: {sorted(missing)}")
    avail = spec_table[spec_table["available"]].sort_values(["KJI", "specification"]).reset_index(drop=True)
    x = list(range(1, len(avail) + 1))
    colors = [PRIMARY_COLOR if primary else "#4D4D4D" for primary in avail["is_primary"]]
    sizes = [14 if primary else 9 for primary in avail["is_primary"]]
    post_hoc = avail["post_hoc"].astype(bool).tolist() if "post_hoc" in avail.columns else [False] * len(avail)
    option_rows = SPEC_OPTION_ROWS + (
        (("weighting", POST_HOC_WINDOW_WEIGHTING, "Weights: 3-yr windows (post hoc)"),) if any(post_hoc) else ()
    )

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38], vertical_spacing=0.04)
    fig.add_trace(
        go.Scatter(
            x=x,
            y=avail["KJI"],
            mode="markers",
            name="KJI by specification",
            marker={
                "color": colors,
                "size": sizes,
                "symbol": ["circle-open" if ph else "circle" for ph in post_hoc],
                "line": {"color": [c if ph else "white" for c, ph in zip(colors, post_hoc)], "width": [2 if ph else 1 for ph in post_hoc]},
            },
            error_y={
                "type": "data",
                "symmetric": False,
                "array": (avail["KJI_p975"] - avail["KJI"]).tolist(),
                "arrayminus": (avail["KJI"] - avail["KJI_p025"]).tolist(),
                "color": "#9A9A9A",
                "thickness": 1.2,
                "width": 3,
            },
            customdata=avail[["specification"]].to_numpy(),
            hovertemplate="%{customdata[0]}<br>KJI = %{y:.4f}<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    primary = avail[avail["is_primary"]]
    if not primary.empty:
        px_ = int(primary.index[0]) + 1
        fig.add_hline(
            y=float(primary["KJI"].iloc[0]), line={"color": PRIMARY_COLOR, "dash": "dot", "width": 1},
            row=1, col=1, name="primary_kji",
        )
        fig.add_annotation(
            x=px_, y=float(primary["KJI"].iloc[0]), xref="x", yref="y", yshift=14,
            text="Primary", showarrow=False, font={"color": PRIMARY_COLOR, "size": 12}, name="primary_label",
        )

    labels = [label for _, _, label in option_rows]
    for row_i, (field, value, label) in enumerate(option_rows):
        if field == "lambda":
            used = np.isclose(avail["lambda"].astype(float), float(value))
        else:
            used = (avail[field] == value).to_numpy()
        fig.add_trace(
            go.Scatter(
                x=x,
                y=[label] * len(x),
                mode="markers",
                marker={
                    "color": [
                        (PRIMARY_COLOR if p else "#3C3C3C") if u else "#E5E5E5"
                        for u, p in zip(used, avail["is_primary"])
                    ],
                    "size": 9,
                    "symbol": "circle",
                },
                hoverinfo="skip",
                showlegend=False,
                name=f"option: {label}",
            ),
            row=2,
            col=1,
        )
    fig.update_yaxes(title="KJI", row=1, col=1)
    fig.update_yaxes(categoryorder="array", categoryarray=labels[::-1], row=2, col=1, title=None)
    fig.update_xaxes(title="Specification (sorted by KJI)", dtick=1, row=2, col=1)
    unavailable = spec_table.loc[~spec_table["available"], "specification"].tolist()
    if unavailable:
        fig.add_annotation(
            x=1.0, y=1.0, xref="paper", yref="paper", xanchor="right", yanchor="bottom", yshift=4,
            showarrow=False, font={"size": 11, "color": "#555555"},
            text=f"{len(unavailable)} specifications unavailable (no publication-year column)",
            name="unavailable",
        )
    if any(post_hoc):
        fig.add_annotation(
            x=0.0, y=1.0, xref="paper", yref="paper", xanchor="left", yanchor="bottom", yshift=4,
            showarrow=False, font={"size": 11, "color": "#555555"},
            text="Open markers: post hoc specifications (3-year windows for sparse years)",
            name="post_hoc_legend",
        )
    title = "Specification curve of KJI" + (f": {corpus}" if corpus else "")
    notes = (POST_HOC_NOTE, SENSITIVITY_NOTE) if any(post_hoc) else (SENSITIVITY_NOTE,)
    _base_layout(fig, title=title, height=600 if any(post_hoc) else 560, notes=notes)
    fig.update_layout(margin={"l": 190})
    return fig


STATIC_EXPORT_UNAVAILABLE_MESSAGE = (
    "PNG/SVG download is unavailable on this server because the static image "
    "exporter (kaleido) could not find Chrome/Chromium. Use the camera icon in the "
    "chart toolbar (top right of each figure) to download it as PNG."
)


def static_export_available() -> bool:
    """Return True if kaleido can export a figure (it needs Chrome/Chromium).

    Any failure (``kaleido``'s ChromeNotFoundError surfaces from plotly as a
    RuntimeError, but a missing package or broken browser raise other errors)
    means the PNG/SVG buttons cannot work, so all exceptions count as unavailable.
    """
    try:
        figure_to_bytes(go.Figure(go.Bar(x=[0], y=[1])), "svg")
    except Exception:
        return False
    return True


def figure_to_bytes(fig: go.Figure, fmt: str) -> bytes:
    """Export a figure as PNG or SVG through kaleido (requires a Chrome/Chromium binary)."""
    fmt = fmt.lower()
    if fmt not in {"png", "svg"}:
        raise ValueError("fmt must be 'png' or 'svg'")
    width = int(fig.layout.width or 1000)
    height = int(fig.layout.height or 500)
    return fig.to_image(format=fmt, width=width, height=height, scale=2 if fmt == "png" else 1)

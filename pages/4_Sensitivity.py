"""Exploratory sensitivity analyses for KRATOS (Phase 2).

Implements the analyses fixed in docs/analysis_plan.md (2026-12-20): lambda
sensitivity, unresolved-gender imputation and a KJI specification curve. All
metrics come from ``kratos_core`` / ``kratos_diagnostics`` through
``kratos_sensitivity``; nothing here changes the primary measurement. Only
aggregated results are offered for download (no record-level data).

Post hoc additions (amendment 2026-12-20b, after viewing real-data results) are
shown when enabled and always labelled as such: 3-year windows for sparse years,
a bootstrap CI for the primary KJI and Manski-type bounds for unresolved gender.
"""

from __future__ import annotations

from datetime import datetime
import json

import pandas as pd
import streamlit as st

import app as base
from kratos_plots import (
    POST_HOC_NOTE,
    SENSITIVITY_NOTE,
    imputation_bounds_figure,
    imputation_distribution_figure,
    lambda_sensitivity_figure,
    specification_curve_figure,
)
from kratos_sensitivity import BOOTSTRAP_B, IMPUTATION_B, SENSITIVITY_SEED, WINDOW_MIN_DOCS, run_sensitivity

st.set_page_config(page_title="KRATOS sensitivity", page_icon="K", layout="wide")
st.title("KRATOS sensitivity analysis (exploratory)")
st.caption(
    "λ sensitivity, unresolved-gender imputation and a KJI specification curve, as fixed in "
    "docs/analysis_plan.md (2026-12-20). These analyses show how the diagnostics depend on "
    "analyst choices; they are not confidence intervals and not rankings of epistemic justice."
)

with st.sidebar:
    st.header("Sensitivity settings")
    B = st.select_slider(
        "Imputation draws (B)",
        options=[100, 250, 500, 1000],
        value=IMPUTATION_B,
        help="Planned specification: 1,000 draws. Lower values are for quick exploration only.",
    )
    seed = st.number_input(
        "Random seed", min_value=0, max_value=2_147_483_647, value=SENSITIVITY_SEED, step=1
    )
    post_hoc = st.toggle(
        "Include post hoc analyses",
        value=False,
        help=(
            "Amendment 2026-12-20b, written after viewing real-data results: 3-year windows for sparse "
            f"publication years, bootstrap CI of the primary KJI (B = {BOOTSTRAP_B:,}) and Manski-type "
            "bounds for unresolved gender. They never enter the planned stability verdict."
        ),
    )
    uploads = st.file_uploader(
        "Upload one or more Scopus/KRATOS CSV files",
        type=["csv"],
        accept_multiple_files=True,
    )

if not uploads:
    st.info(
        "Upload raw Scopus CSVs or record-level KRATOS demographic-audit CSVs. A publication-year "
        "column is needed for the year-normalised specifications; the cross-corpus ordering "
        "analyses need at least two corpora."
    )
    st.stop()

try:
    first_df = base._read_csv_bytes(uploads[0].getvalue())
except Exception as exc:
    st.error(str(exc))
    st.stop()

inferred_author = base._find_column(first_df, base.AUTHOR_CANDIDATES)
inferred_aff = base._find_column(first_df, base.AFFILIATION_CANDIDATES)
inferred_country = base._find_column(first_df, base.COUNTRY_CANDIDATES)
inferred_weight = base._find_column(first_df, base.WEIGHT_CANDIDATES)
inferred_year = base._find_column(first_df, base.YEAR_CANDIDATES)

with st.expander("Column mapping", expanded=not bool(inferred_weight)):
    columns = list(first_df.columns)
    if not columns:
        st.error("The uploaded CSV has no columns.")
        st.stop()

    author_options = ["<pre-enriched / none>"] + columns
    author_default = author_options.index(inferred_author) if inferred_author in author_options else 0
    author_selection = st.selectbox("Author names", author_options, index=author_default)
    author_col = None if author_selection.startswith("<") else author_selection

    aff_options = ["<none>"] + columns
    aff_default = aff_options.index(inferred_aff) if inferred_aff in aff_options else 0
    aff_selection = st.selectbox("Authors with affiliations", aff_options, index=aff_default)
    affiliations_col = None if aff_selection == "<none>" else aff_selection

    country_options = ["<none>"] + columns
    country_default = country_options.index(inferred_country) if inferred_country in country_options else 0
    country_selection = st.selectbox("First-author country", country_options, index=country_default)
    country_col = None if country_selection == "<none>" else country_selection

    weight_default = columns.index(inferred_weight) if inferred_weight in columns else 0
    weight_col = st.selectbox("Citation count", columns, index=weight_default)

    year_options = ["<none>"] + columns
    year_default = year_options.index(inferred_year) if inferred_year in year_options else 0
    year_selection = st.selectbox("Publication year", year_options, index=year_default)
    year_col = None if year_selection == "<none>" else year_selection

run = st.button("Run sensitivity analysis", type="primary")
if not run:
    st.stop()

corpora = {}
for upload in uploads:
    name = upload.name.rsplit(".", 1)[0]
    try:
        raw = base._read_csv_bytes(upload.getvalue())
        corpora[name] = base._prepare_corpus(
            raw,
            author_col=author_col,
            affiliations_col=affiliations_col,
            country_col=country_col,
            weight_col=weight_col,
        )
    except Exception as exc:
        st.error(f"{upload.name}: {exc}")

if not corpora:
    st.stop()

with st.spinner(f"Running sensitivity analyses (B = {int(B):,})…"):
    results = run_sensitivity(
        corpora,
        B=int(B),
        seed=int(seed),
        group_col="group",
        weight_col="_weight_numeric",
        year_col=year_col,
        post_hoc=post_hoc,
    )

multi = len(corpora) > 1


def _round(frame: pd.DataFrame, digits: int = 4) -> pd.DataFrame:
    out = frame.copy()
    for col in out.select_dtypes("number").columns:
        out[col] = out[col].round(digits)
    return out


# 1. Lambda ------------------------------------------------------------------
st.header("1. Sensitivity to λ")
base._render_figure(
    lambda_sensitivity_figure(results["lambda"]), stem="kratos_sensitivity_lambda", key="lambda"
)
if multi:
    st.markdown("**Cross-corpus KJI ranking by λ** (reversals relative to the previous λ and to λ = 0.5)")
    st.dataframe(results["lambda_ranking"], width="stretch", hide_index=True)
else:
    st.caption("Ranking by λ needs at least two corpora.")

# 2. Imputation --------------------------------------------------------------
st.header("2. Unresolved gender proxy: imputation" + (" and bounds" if post_hoc else ""))
share = results["imputation_share_ranking_changed"] if multi else None
if post_hoc:
    st.caption(f"**Post hoc** (bootstrap CI and bounds). {POST_HOC_NOTE}")
    figure = imputation_bounds_figure(
        results["imputation_draws"],
        results["imputation_summary"],
        bootstrap=results["bootstrap"],
        bounds=results["bounds"],
        share_ranking_changed=share,
    )
else:
    figure = imputation_distribution_figure(
        results["imputation_draws"], results["imputation_summary"], share_ranking_changed=share
    )
base._render_figure(figure, stem="kratos_sensitivity_imputation", key="imputation")
st.dataframe(_round(results["imputation_summary"]), width="stretch", hide_index=True)
if post_hoc:
    st.markdown("**Post hoc: bootstrap 95% CI of the primary KJI** (resolved set, raw citations, λ = 0.5)")
    st.dataframe(_round(results["bootstrap"]), width="stretch", hide_index=True)
    if multi:
        st.markdown(
            "**Post hoc: pairwise bootstrap comparison** — share of draws keeping the observed order "
            "and 95% interval of the KJI difference (draws paired by index; independent samples)"
        )
        st.dataframe(_round(results["bootstrap_pairs"]), width="stretch", hide_index=True)
    st.markdown("**Post hoc: Manski-type bounds of KJI over assignments of unresolved gender**")
    st.dataframe(_round(results["bounds"]), width="stretch", hide_index=True)
    st.caption(
        "Bounds: minimum and maximum KJI over every female/male assignment of the unresolved-gender records "
        "with known region, on the continuous relaxation of each region's (documents, citations) envelope, "
        "so they are an outer bound; argmin/argmax give the assignment counts and citations. Corners: each "
        "region all female or all male, as in the manuscript. The observed KJI uses the resolved set only "
        "and is a different estimand: it need not lie within the bounds."
    )
if multi:
    st.markdown("**Pairwise order reversals under imputation**")
    st.dataframe(_round(results["imputation_pairs"]), width="stretch", hide_index=True)
st.caption(
    "Unresolved gender is imputed only for records with known Global North/South geography, "
    "using the observed resolved female share of that region; geography-unknown records stay excluded. "
    "This is a measurement-sensitivity scenario, not an estimate of any author's gender. "
    "Each corpus uses an independent random stream (SeedSequence(master seed).spawn(k), assigned by "
    "alphabetical corpus name); the same stream is reused for every specification of that corpus."
)
with st.expander("Random streams per corpus"):
    st.dataframe(results["random_streams"], width="stretch", hide_index=True)

# 3. Specification curve -----------------------------------------------------
st.header("3. Specification curve (multiverse)")
for name, table in results["specifications"].items():
    base._render_figure(
        specification_curve_figure(table, corpus=name),
        stem=f"{name}_kratos_specification_curve",
        key=f"spec_{name}",
    )
if post_hoc:
    sparse = results["sparse_years"]
    st.caption(
        f"**Post hoc** open markers: year-normalised weights where publication years with fewer than "
        f"{WINDOW_MIN_DOCS} documents use a centred 3-year window. Sparse years: "
        + "; ".join(f"{r.corpus}: {r.sparse_years or 'none'}" for r in sparse.itertuples())
        + "."
    )
    st.dataframe(sparse, width="stretch", hide_index=True)
    still = sparse[sparse["n_sparse_after_windowing"] > 0]
    if not still.empty:
        st.warning(
            "Sparse after windowing (fewer than "
            f"{WINDOW_MIN_DOCS} documents even in the 3-year window): "
            + "; ".join(f"{r.corpus}: {r.sparse_after_windowing}" for r in still.itertuples())
        )
if multi:
    st.markdown("**Cross-corpus KJI ranking by specification**" + (" (post hoc rows flagged)" if post_hoc else ""))
    st.dataframe(results["multiverse_ranking"], width="stretch", hide_index=True)

# Stability verdict ----------------------------------------------------------
if multi:
    st.header("Ordering stability (plan definition)")
    verdict = results["stability"]
    checks = (
        f"λ in [0.25, 0.75]: {'same ranking' if verdict['lambda_stable'] else 'ranking changes at λ = ' + ', '.join(f'{v:g}' for v in verdict['lambda_values_changing_ranking'])}; "
        f"imputation: ranking preserved in {verdict['imputation_share_ranking_preserved']:.1%} of draws (threshold 95%); "
        f"multiverse: {'same ranking in all specifications' if verdict['multiverse_stable'] else 'ranking changes in ' + str(len(verdict['multiverse_specifications_changing_ranking'])) + ' specification(s)'}."
    )
    if verdict["stable"]:
        st.success("The cross-corpus KJI ordering is stable under the planned criteria. " + checks)
    else:
        st.warning("The cross-corpus KJI ordering is not stable under the planned criteria. " + checks)
    if post_hoc:
        changed = results["post_hoc_multiverse_specifications_changing_ranking"]
        st.caption(
            "**Post hoc**, not part of the verdict: the 3-year-window specifications "
            + ("give the primary ranking." if not changed else "change the ranking in: " + "; ".join(changed) + ".")
        )

# Downloads ------------------------------------------------------------------
st.header("Download aggregated results")
tables = {
    "random_streams": results["random_streams"],
    "lambda_sensitivity": results["lambda"],
    "lambda_ranking": results["lambda_ranking"],
    "imputation_summary": results["imputation_summary"],
    "imputation_pairs": results["imputation_pairs"],
    "specification_curve": results["specification_curve"],
    "multiverse_ranking": results["multiverse_ranking"],
}
if post_hoc:
    tables.update(
        {
            "post_hoc_bootstrap": results["bootstrap"],
            "post_hoc_bounds": results["bounds"],
            "post_hoc_sparse_years": results["sparse_years"],
            **({"post_hoc_bootstrap_pairs": results["bootstrap_pairs"]} if multi else {}),
        }
    )
buttons = st.container(horizontal=True)
for label, frame in tables.items():
    buttons.download_button(
        f"{label}.csv",
        data=frame.to_csv(index=False).encode("utf-8"),
        file_name=f"kratos_{label}.csv",
        mime="text/csv",
        icon=":material/download:",
        key=f"csv_{label}",
        on_click="ignore",
    )

snapshot = {
    "generated_at": datetime.now().isoformat(),
    "app_version": base.APP_VERSION,
    "analysis_plan": "docs/analysis_plan.md, entry 2026-12-20 + amendment 2026-12-20 (independent per-corpus random streams)"
    + (" + post hoc amendment 2026-12-20b (year windows, bootstrap, Manski-type bounds)" if post_hoc else ""),
    "post_hoc": bool(post_hoc),
    "B": int(B),
    "master_seed": int(seed),
    "random_streams": results["random_streams"].to_dict(orient="records"),
    "column_mappings": {
        "author": author_col,
        "affiliations": affiliations_col,
        "country": country_col,
        "weight": weight_col,
        "year": year_col,
    },
    "corpora": {name: int(len(frame)) for name, frame in corpora.items()},
    "stability": results["stability"],
    **(
        {
            "post_hoc_bootstrap_B": BOOTSTRAP_B,
            "post_hoc_bootstrap_seeds": results["bootstrap"][["corpus", "seed_entropy", "seed_spawn_key"]].to_dict(orient="records"),
            "post_hoc_multiverse_specifications_changing_ranking": results.get("post_hoc_multiverse_specifications_changing_ranking"),
        }
        if post_hoc
        else {}
    ),
}
buttons.download_button(
    "sensitivity_snapshot.json",
    data=json.dumps(snapshot, indent=2, ensure_ascii=False, default=str).encode("utf-8"),
    file_name=f"kratos_sensitivity_snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
    mime="application/json",
    icon=":material/download:",
    key="snapshot_json",
    on_click="ignore",
)

st.caption(f"{SENSITIVITY_NOTE} Downloads contain aggregated results only, no record-level data.")

"""Step 1 - load and clean HMDA data."""

import plotly.express as px
import streamlit as st

from trustlens import config as C
from trustlens.data import clean_hmda, group_outcomes, load_csv, summarise
from trustlens.synthetic import generate_hmda_like
from ui import (panel, hero, insight, kpi_row, next_step, pct, refresh_status,
                reset_from, setup_page)

setup_page("df")
hero("df", "Load & prepare data", "Choose an HMDA CSV and prepare it for training.")


@st.cache_data(show_spinner=False)
def _synthetic(n: int):
    return generate_hmda_like(n)


@st.cache_data(show_spinner=False)
def _read(file):
    file.seek(0)
    return load_csv(file)


pending = st.session_state.get("pending_hmda_upload")
with st.container(border=True, key="trustlens_upload"):
    heading, actions = st.columns([3, 1])
    heading.subheader("Choose your data")
    with actions.container(horizontal=True, horizontal_alignment="right", key="trustlens_demo"):
        st.button("Try demo", type="tertiary", on_click=st.session_state.update,
                  args=({"hmda_source": "Demo data"},))

    source = st.segmented_control(
        "Data source", ["Demo data", "Upload HMDA CSV"], default="Upload HMDA CSV",
        label_visibility="collapsed", key="hmda_source",
    ) or "Upload HMDA CSV"

    upload = None
    if source == "Upload HMDA CSV":
        upload = st.file_uploader("HMDA 2024 CSV", type="csv", label_visibility="collapsed")
        if pending is not None and upload is None:
            upload = pending
            st.caption(f"Selected on Home: {pending.name}")
    else:
        insight("Synthetic demo data with known, planted biases.", "info")

    size, options = st.columns(2, vertical_alignment="center")
    sample = size.number_input("Sample size", 5_000, 200_000, 30_000, 5_000,
                               help="Use a stratified sample to keep training fast.")
    filters = options.toggle("Like-for-like loans only", True,
                             help="Home purchase, first lien, owner-occupied, single-family, closed-end.")

    with st.container(key="trustlens_next", horizontal=True,
                      horizontal_alignment="distribute", vertical_alignment="center"):
        st.caption("Next step: Train & compare")
        go = st.button("Load & clean data", type="primary",
                       disabled=(source == "Upload HMDA CSV" and upload is None))

if go:
    with st.spinner("Loading and cleaning..."):
        try:
            raw = _synthetic(int(sample * 1.4)) if upload is None else _read(upload)
            df, rep = clean_hmda(raw, apply_population_filters=filters, sample_size=int(sample))
        except Exception as e:
            st.error(f"Could not process this file: {e}")
            st.stop()
    st.session_state.pop("pending_hmda_upload", None)
    reset_from("df")
    st.session_state.df, st.session_state.cleaning = df, rep
    st.session_state.data_source = "Synthetic demo" if upload is None else upload.name
    st.toast("Data ready", icon="✅")
    refresh_status()

if "df" not in st.session_state:
    st.stop()

df, rep = st.session_state.df, st.session_state.cleaning
s = summarise(df)
raw_rows = rep.steps[0][1]
kpi_row([
    {"label": "Applications", "value": f"{s['rows']:,}", "icon": "folder_open",
     "hint": f"from {raw_rows:,} raw records", "tone": "brand"},
    {"label": "Approval rate", "value": pct(s["approval_rate"]), "icon": "thumb_up", "tone": "green",
     "hint": "lender decisions"},
    {"label": "Denial rate", "value": pct(s["denial_rate"]), "icon": "thumb_down", "tone": "amber",
     "hint": "the minority class"},
    {"label": "Leakage columns removed", "value": len(rep.leakage_removed), "icon": "shield",
     "tone": "purple", "hint": "known only after the decision"},
])

g = group_outcomes(df, "race_group")
g_valid = g[~g["race_group"].isin(["Not available", "Joint"])]
if len(g_valid) >= 2:
    hi, lo = g_valid.iloc[0], g_valid.iloc[-1]
    ratio = lo["Approval rate"] / hi["Approval rate"]
    insight(f"In the lender's own decisions, <b>{lo['race_group']}</b> applicants were approved at "
            f"<b>{lo['Approval rate']:.1%}</b> vs <b>{hi['Approval rate']:.1%}</b> for <b>{hi['race_group']}</b> "
            f"applicants, a ratio of <b>{ratio:.2f}</b>. Public HMDA has no credit scores, so treat this "
            f"as a disparity to investigate, not proof of discrimination.",
            "warn" if ratio < 0.8 else "info")

tab1, tab2, tab3 = st.tabs(["Outcomes by group", "Cleaning log", "Preview & features"])

with tab1:
    attr = st.segmented_control("Protected attribute", list(C.SENSITIVE_ATTRIBUTES),
                                format_func=C.SENSITIVE_ATTRIBUTES.get, default="race_group")
    attr = attr or "race_group"
    g = group_outcomes(df, attr)
    with panel():
        fig = px.bar(g, x=attr, y="Approval rate", text=g["Approval rate"].map(pct),
                     hover_data=["Applications"], color_discrete_sequence=[C.PALETTE[0]])
        fig.update_traces(marker_line_width=0, textposition="outside")
        fig.update_layout(title="Observed approval rate by group", yaxis_tickformat=".0%",
                          xaxis_title=None, yaxis_title=None, height=380, yaxis_range=[0, 1.08])
        st.plotly_chart(fig, alt="Bar chart of observed approval rate per group")
    st.caption("Lender decisions before any model. Groups under 30 applications are hidden.")

with tab2:
    log = rep.as_frame()
    with panel():
        fig = px.funnel(log, x="Rows remaining", y="Step", color_discrete_sequence=[C.PALETTE[0]])
        fig.update_layout(title="From raw file to model-ready data", height=340, yaxis_title=None)
        st.plotly_chart(fig, alt="Funnel of rows remaining after each cleaning step")
    st.dataframe(log, hide_index=True)
    st.markdown("**Leakage columns removed:** "
                + (", ".join(f"`{c}`" for c in rep.leakage_removed) or "none present"))
    if rep.derived:
        st.info("Adjusted for this file: " + "; ".join(rep.derived), icon=":material/build:")
    if rep.filters_skipped:
        st.warning("Filter columns not found in this file (skipped): " + ", ".join(rep.filters_skipped))

with tab3:
    st.dataframe(df.head(200), height=320)
    c1, c2 = st.columns(2)
    c1.markdown("**Model inputs**\n\n" + "\n".join(
        f"- {C.FEATURE_LABELS.get(f, f)}" for f in C.NUMERIC_FEATURES + C.CATEGORICAL_FEATURES))
    c2.markdown("**Audit-only attributes** (never model inputs)\n\n" + "\n".join(
        f"- {v}" for v in C.SENSITIVE_ATTRIBUTES.values()))

next_step("df")

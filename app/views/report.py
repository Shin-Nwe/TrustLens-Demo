"""Step 6 - assemble and download the audit report."""

import plotly.express as px
import streamlit as st

from trustlens import config as C
from trustlens.data import summarise
from trustlens.explain import global_importance
from trustlens.fairness import tradeoff_table
from trustlens.report import build_json, build_report
from ui import panel, STAGES, STEPS, card, hero, insight, kpi_row, require, section, setup_page

setup_page("report")
hero("report", "Audit report",
     "A model card assembled only from results measured in this session. Stages you have not run are clearly "
     "marked, so a partial audit is never mistaken for a complete one.")
require("df")

ss = st.session_state
ctx = {"source": ss.get("data_source", "unknown"), "summary": summarise(ss.df),
       "cleaning": ss.cleaning.as_frame()}
if "tr" in ss:
    name = ss.model_name
    ctx.update(leaderboard=ss.tr.leaderboard, model_name=name, threshold=ss.tr.models[name].threshold,
               costs=(ss.tr.cost_false_approval, ss.tr.cost_false_denial))
if "shap" in ss:
    ctx["importance"] = global_importance(ss.shap)
if "fair" in ss:
    f = ss.fair
    ctx.update(fairness_attr=C.SENSITIVE_ATTRIBUTES[f["attr"]],
               fairness_table=tradeoff_table(f["base"], f["mits"], f["model"]),
               fairness_by_group=f["base"].by_group,
               fairness_after_by_group=[(m.name, m.audit.by_group) for m in f["mits"]], rating=f["base"].rating)
if "seg" in ss:
    ctx["segments"] = ss.seg.profiles
ctx.update(carbon_totals=ss.carbon.totals(), carbon_table=ss.carbon.as_frame())

# --- completeness checklist -----------------------------------------------------
section("Audit completeness", "Each stage adds a section to the report.")
cols = st.columns(len(STAGES))
for col, (key, label, page, ico) in zip(cols, STEPS[:len(STAGES)]):
    done = key in ss
    col.markdown(card(label, "Included in report" if done else "Not run yet - marked as missing",
                      ico, "done" if done else "locked"), unsafe_allow_html=True)
    if not done:
        col.page_link(page, label=f"Run {label}", icon=":material/arrow_forward:")
done_n = sum(k in ss for k, _ in STAGES)
if done_n < len(STAGES):
    insight(f"{len(STAGES) - done_n} of {len(STAGES)} stages have not been run. You can still download the report; "
            "the missing sections are clearly labelled.", "warn")
else:
    insight("All stages complete. This report is a full audit of the selected model.", "good")

# --- environmental footprint ----------------------------------------------------
section("Environmental footprint", "Estimated with CodeCarbon using UK grid carbon intensity.")
t = ss.carbon.totals()
kpi_row([
    {"label": "Compute time", "value": f"{t['seconds']:.1f} s", "icon": "timer", "tone": "blue"},
    {"label": "Energy (estimate)", "value": f"{t['wh']:.3f} Wh", "icon": "bolt", "tone": "amber"},
    {"label": "Emissions (estimate)", "value": f"{t['g_co2']:.4f} g", "icon": "eco", "tone": "green",
     "hint": "CO2-equivalent"},
])
log = ss.carbon.as_frame()
if not log.empty:
    by_step = log.groupby("Step", as_index=False)["Duration (s)"].sum().sort_values("Duration (s)")
    with panel():
        fig = px.bar(by_step, x="Duration (s)", y="Step", orientation="h", text_auto=".1f",
                     color_discrete_sequence=["#0E7C7B"])
        fig.update_layout(title="Where the compute went", height=80 + 38 * len(by_step), yaxis_title=None)
        st.plotly_chart(fig, alt="Compute time per audit step")
    st.caption("Figures are approximate; they are most useful for comparing approaches "
               "(e.g. hyper-parameter tuning and in-processing mitigation cost more).")

# --- downloads and preview ------------------------------------------------------
section("Download")
md = build_report(ctx)
c1, c2, _ = st.columns([1, 1, 2])
c1.download_button("Report (Markdown)", md, "trustlens_audit.md", "text/markdown",
                   type="primary", icon=":material/download:")
c2.download_button("Metrics (JSON)", build_json(ctx), "trustlens_audit.json", "application/json",
                   icon=":material/data_object:")

with st.expander("Preview the report", expanded=False, icon=":material/visibility:"):
    st.markdown(md)

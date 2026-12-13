"""Step 5 - clustering in SHAP space to find error segments."""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from trustlens import config as C
from trustlens.carbon import track
from trustlens.segments import segment
from ui import (panel, empty_state, hero, insight, kpi_row, next_step, refresh_status, require, section,
                setup_page)

setup_page("seg")
hero("seg", "Error segments (clustering)",
     "Applicants are clustered by their SHAP explanations, not their raw data, so each segment is a group the "
     "model reasons about in the same way. Profiling segments shows where the model fails, and who is affected.")
require("df", "tr", "shap")

tr, sr = st.session_state.tr, st.session_state.shap
name = st.session_state.model_name

with panel():
    st.markdown("**Clustering settings**")
    c1, c2, c3 = st.columns(3, gap="large")
    method = c1.selectbox("Algorithm", ["K-Means", "HDBSCAN"],
                          help="K-Means: you choose K (or let silhouette decide). "
                               "HDBSCAN: density-based, finds K itself and flags outliers.")
    auto = c2.toggle("Choose K automatically (silhouette)", True, disabled=method != "K-Means")
    k = None if (auto or method != "K-Means") else c2.slider("K", 2, 8, 4)
    proj = c3.selectbox("2-D projection", ["UMAP", "PCA"], help="Only affects the picture, not the clusters.")
    run = st.button("Find segments", type="primary", icon=":material/scatter_plot:")

if run:
    pred = tr.models[name].predict(tr.X_test)[sr.index]
    with st.spinner("Clustering..."), track(st.session_state.carbon, f"Clustering ({method})"):
        st.session_state.seg = segment(sr, tr.y_test.values[sr.index], pred,
                                       tr.s_test.iloc[sr.index].reset_index(drop=True),
                                       method=method, k=k, projection=proj)
    refresh_status()

if "seg" not in st.session_state:
    empty_state("No segments yet", "Choose an algorithm and click <b>Find segments</b> (about 10 seconds).",
                "scatter_plot")
    st.stop()

seg = st.session_state.seg
worst = seg.profiles.sort_values("Error rate", ascending=False).iloc[0]
overall_err = float((seg.profiles["Error rate"] * seg.profiles["Applicants"]).sum() / seg.profiles["Applicants"].sum())
kpi_row([
    {"label": "Segments found", "value": seg.k, "icon": "category", "tone": "brand", "hint": seg.method},
    {"label": "Silhouette score", "value": f"{seg.silhouette:.2f}", "icon": "hub", "tone": "blue",
     "hint": "-1 to 1 · above ~0.25 = real structure"},
    {"label": "Highest-error segment", "value": worst["Cluster"], "icon": "report", "tone": "red",
     "hint": f"{worst['Error rate']:.0%} errors vs {overall_err:.0%} overall"},
])
insight(f"<b>{worst['Cluster']}</b> ({worst['Applicants']:,} applicants) has the highest error rate "
        f"(<b>{worst['Error rate']:.0%}</b>). {worst['Main drivers']}. Check the composition chart below to see "
        f"whether any group is over-represented there.", "warn" if worst["Error rate"] > 1.3 * overall_err else "info")

names = np.where(seg.labels == -1, "Outliers", np.char.add("Segment ", (seg.labels + 1).astype(str)))
pred = tr.models[name].predict(tr.X_test)[sr.index]
actual = tr.y_test.values[sr.index]
plot = seg.embedding.assign(
    Segment=names,
    Outcome=np.select([(pred == 0) & (actual == 1), (pred == 1) & (actual == 0)],
                      ["Wrongly denied", "Wrongly approved"], default="Correct"),
    **{C.SENSITIVE_ATTRIBUTES[a]: tr.s_test[a].values[sr.index] for a in tr.s_test.columns})

colour_by = st.segmented_control("Colour points by", ["Segment", "Outcome", *C.SENSITIVE_ATTRIBUTES.values()],
                                 default="Segment") or "Segment"
plot = plot.sort_values(colour_by)
fig = px.scatter(plot, x="x", y="y", color=colour_by, symbol=colour_by if plot[colour_by].nunique() <= 8 else None,
                 opacity=0.7, color_discrete_sequence=C.PALETTE, hover_data=["Segment", "Outcome"])
fig.update_traces(marker=dict(size=6))
fig.update_layout(height=480, xaxis_title=None, yaxis_title=None,
                  xaxis_showticklabels=False, yaxis_showticklabels=False)
with panel():
    st.plotly_chart(fig, alt="2-D map of applicants coloured by segment, outcome or group")
st.caption("Each point is a test applicant positioned by how similar their explanations are. Colour and "
           "marker shape both encode the selected category.")

section("Segment profiles", "Size, error rates and the main reasons behind each segment's decisions.")
prof = seg.profiles
st.dataframe(prof.style.format({"Share": "{:.1%}", "Actual denial rate": "{:.1%}",
                                "Predicted denial rate": "{:.1%}", "Error rate": "{:.1%}",
                                "False denial rate": "{:.1%}"})
             .background_gradient(subset=["Error rate"], cmap="Oranges"),
             hide_index=True, column_config={"Main drivers": None})
for _, r in prof.iterrows():
    st.markdown(f"- **{r['Cluster']}** ({r['Applicants']:,} applicants, error rate "
                f"{r['Error rate']:.0%}): {r['Main drivers']}")

section("Who is in each segment?", "Compare each segment's mix with the 'All applicants' row.")
attr = st.segmented_control("Protected attribute", list(C.SENSITIVE_ATTRIBUTES),
                            format_func=C.SENSITIVE_ATTRIBUTES.get, default="race_group") or "race_group"
prefix = C.SENSITIVE_ATTRIBUTES[attr] + ": "
comp = seg.composition[[c for c in seg.composition.columns if c.startswith(prefix)]]
comp.columns = [c.replace(prefix, "") for c in comp.columns]
overall = pd.Series(tr.s_test[attr].values[sr.index]).value_counts(normalize=True)
comp.loc["All applicants"] = overall.reindex(comp.columns).fillna(0)
fig = px.imshow(comp, text_auto=".0%", aspect="auto", color_continuous_scale=["#F4F6F8", "#0F5C63"])
fig.update_layout(height=60 + 45 * len(comp), coloraxis_showscale=False, xaxis_title=None, yaxis_title=None)
with panel():
    st.plotly_chart(fig, alt="Heatmap of group composition for each segment")
st.caption("Compare each segment's mix with the 'All applicants' row. A group that is over-represented in a "
           "high-error segment is being failed disproportionately - a lead for the fairness investigation.")

next_step("seg")

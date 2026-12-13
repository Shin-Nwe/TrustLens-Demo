"""Step 4 - Advanced feature: fairness audit and bias mitigation (Fairlearn)."""

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from trustlens import config as C
from trustlens.carbon import track
from trustlens.fairness import FOUR_FIFTHS, mitigate, tradeoff_table
from ui import (panel, badge, empty_state, hero, insight, kpi_row, next_step, pct, refresh_status, require,
                setup_page)

setup_page("fair")
hero("fair", "Fairness audit & bias mitigation",
     "Fairlearn measures how the model treats each protected group, then compares two published mitigation "
     "methods: group-aware thresholds (post-processing) and constrained retraining (in-processing).",
     advanced=True)
require("df", "tr")

tr = st.session_state.tr
name = st.session_state.model_name

with panel():
    st.markdown("**Audit settings**")
    c1, c2, c3 = st.columns([2, 2, 1], gap="large")
    attr = c1.selectbox("Protected attribute", list(C.SENSITIVE_ATTRIBUTES),
                        index=list(C.SENSITIVE_ATTRIBUTES).index("age_group"),
                        format_func=C.SENSITIVE_ATTRIBUTES.get)
    constraint = c2.selectbox("Fairness goal for mitigation", ["Equalised odds", "Demographic parity"],
                              help="Equalised odds: equal error rates across groups. "
                                   "Demographic parity: equal approval rates across groups.")
    min_n = c3.number_input("Min group size", 30, 1000, 100, 10,
                            help="Groups smaller than this in any split are excluded - their metrics are too noisy.")
    run = st.button(f"Run audit & mitigation on {name}", type="primary", icon=":material/balance:")

if run:
    with st.spinner("Auditing and mitigating (in-processing retrains the model several times)..."), \
            track(st.session_state.carbon, f"Fairness mitigation ({attr})"):
        try:
            base, mits = mitigate(tr, name, attr, constraint, min_count=int(min_n))
        except Exception as e:
            st.error(f"Mitigation failed: {e}. Try a smaller minimum group size or another attribute.")
            st.stop()
    st.session_state.fair = {"base": base, "mits": mits, "attr": attr,
                             "constraint": constraint, "model": name}
    refresh_status()

if "fair" not in st.session_state:
    empty_state("No audit yet", "Choose a protected attribute and a fairness goal, then click <b>Run audit</b>. "
                "In-processing mitigation retrains the model several times (about 5-20 seconds).", "balance")
    st.stop()

f = st.session_state.fair
base, mits = f["base"], f["mits"]
label = C.SENSITIVE_ATTRIBUTES[f["attr"]]
colour, verdict = base.rating
st.markdown(f"<h3 style='margin:.4rem 0 .8rem'>{label} · {f['model']} &nbsp; {badge(colour, verdict)}</h3>",
            unsafe_allow_html=True)

s = base.summary
di = s["Disparate impact ratio"]
kpi_row([
    {"label": "Disparate impact ratio", "value": f"{di:.2f}", "icon": "balance",
     "tone": "green" if di >= 0.9 else ("amber" if di >= FOUR_FIFTHS else "red"),
     "hint": "lowest ÷ highest approval rate (0.80 screening reference)"},
    {"label": "Approval-rate gap", "value": f"{s['Demographic parity diff']:.1%}", "icon": "stacked_bar_chart",
     "tone": "blue", "hint": "demographic parity difference"},
    {"label": "Equalised-odds gap", "value": f"{s['Equalised odds diff']:.1%}", "icon": "rule",
     "tone": "purple", "hint": "largest error-rate difference"},
    {"label": "False-denial gap", "value": f"{s['False denial gap']:.1%}", "icon": "person_off",
     "tone": "amber", "hint": "model denied, lender approved"},
])
g0 = base.by_group
hi, lo = g0.iloc[0], g0.iloc[-1]
insight(f"The model approves <b>{lo['Group']}</b> applicants at <b>{lo['Approval rate']:.1%}</b>, which is "
        f"<b>{di:.2f}×</b> the rate for <b>{hi['Group']}</b> applicants "
        f"({hi['Approval rate']:.1%}). "
        + ("This passes the four-fifths rule." if di >= FOUR_FIFTHS else "This <b>fails</b> the four-fifths rule."),
        "good" if di >= 0.9 else ("warn" if di >= FOUR_FIFTHS else "bad"))
table_preview = tradeoff_table(base, mits, f["model"])
gap_key = "Equalised odds diff" if f["constraint"] == "Equalised odds" else "Demographic parity diff"
best_row = table_preview.iloc[1:].sort_values(gap_key).iloc[0]
base_row = table_preview.iloc[0]
if best_row[gap_key] < base_row[gap_key]:
    insight(f"For your goal (<b>{f['constraint'].lower()}</b>), <b>{best_row['Approach']}</b> reduces the gap from "
            f"{base_row[gap_key]:.1%} to <b>{best_row[gap_key]:.1%}</b>, with balanced accuracy "
            f"{base_row['Balanced accuracy']:.3f} → {best_row['Balanced accuracy']:.3f}. "
            "See the trade-off tab for the full comparison.", "info")
else:
    insight(f"Neither mitigation reduced the <b>{f['constraint'].lower()}</b> gap on the test set (original "
            f"{base_row[gap_key]:.1%}; best mitigated {best_row[gap_key]:.1%}). Mitigation is fitted on the "
            "validation split and did not transfer to the test set here - do not rely on it without further work.",
            "warn")

tab_a, tab_b, tab_c = st.tabs(["Audit by group", "Mitigation trade-off", "Before vs after"])

with tab_a:
    g = base.by_group
    c1, c2 = st.columns(2)
    fig = px.bar(g, x="Group", y="Approval rate", text=g["Approval rate"].map(pct),
                 color_discrete_sequence=[C.PALETTE[0]])
    top = g["Approval rate"].max()
    fig.add_hline(y=top * FOUR_FIFTHS, line_dash="dash", line_color="#D55E00",
                  annotation_text="four-fifths line", annotation_position="bottom left")
    fig.update_layout(title="Model approval rate", yaxis_tickformat=".0%", height=380, xaxis_title=None)
    with c1, panel():
        st.plotly_chart(fig, alt="Approval rate per group with four-fifths reference line")
    fig = px.bar(g, x="Group", y="False denial rate", text=g["False denial rate"].map(pct),
                 color_discrete_sequence=[C.PALETTE[5]])
    fig.update_layout(title="False denial rate (model denied, lender approved)", yaxis_tickformat=".0%",
                      height=380, xaxis_title=None)
    with c2, panel():
        st.plotly_chart(fig, alt="False-negative rate per group")
    st.dataframe(g.style.format({c: "{:.1%}" for c in g.columns if c not in ("Group", "Applications")}),
                 hide_index=True)
    st.caption("False negatives are model denials on applications lenders approved. HMDA does not establish creditworthiness or repayment outcomes.")
    st.caption("Groups falling below the dashed line are approved at less than 80% of the most-approved "
               "group's rate. 'Not available' and small groups are excluded from the audit.")

with tab_b:
    table = tradeoff_table(base, mits, f["model"])
    fig = go.Figure()
    for i, row in table.iterrows():
        fig.add_trace(go.Scatter(
            x=[row["Equalised odds diff" if f["constraint"] == "Equalised odds" else "Demographic parity diff"]],
            y=[row["Balanced accuracy"]], mode="markers+text", text=[row["Approach"].split(" (")[0]],
            textposition="top center", cliponaxis=False, marker=dict(size=16, color=C.PALETTE[i], symbol=["circle", "square", "diamond"][i]),
            name=row["Approach"]))
    gap_col = "Equalised odds diff" if f["constraint"] == "Equalised odds" else "Demographic parity diff"
    span = table[gap_col].max() - table[gap_col].min() or 0.01
    fig.update_xaxes(range=[max(0, table[gap_col].min() - 0.35 * span), table[gap_col].max() + 0.35 * span])
    yspan = table["Balanced accuracy"].max() - table["Balanced accuracy"].min() or 0.01
    fig.update_yaxes(range=[table["Balanced accuracy"].min() - 0.3 * yspan, table["Balanced accuracy"].max() + 0.4 * yspan])
    fig.update_layout(title=f"Accuracy vs unfairness ({f['constraint'].lower()} gap)",
                      xaxis_title="Unfairness gap (lower is fairer) →", yaxis_title="Balanced accuracy (higher is better)",
                      height=420, xaxis_tickformat=".0%")
    with panel():
        st.plotly_chart(fig, alt="Scatter of balanced accuracy against fairness gap for each approach")
    st.dataframe(table.style.format({c: "{:.3f}" for c in table.columns if c != "Approach"})
                 .highlight_min(subset=["Demographic parity diff", "Equalised odds diff"], color="#E3F5EE"),
                 hide_index=True)
    for mt in mits:
        st.markdown(f"- **{mt.name}** ({mt.seconds:.1f}s): {mt.note}")
    st.caption("The ideal point is top-left: accurate and fair. In practice mitigation usually trades a "
               "little accuracy for a smaller gap - and improving one fairness metric can worsen another.")

with tab_c:
    choice = st.segmented_control("Compare the original model with", [mt.name for mt in mits],
                                  default=mits[0].name) or mits[0].name
    after = next(mt for mt in mits if mt.name == choice).audit.by_group
    comp = base.by_group[["Group", "Approval rate", "False denial rate"]].merge(
        after[["Group", "Approval rate", "False denial rate"]], on="Group", suffixes=(" (before)", " (after)"))
    metric = st.segmented_control("Metric", ["Approval rate", "False denial rate"],
                                  default="Approval rate") or "Approval rate"
    long = comp.melt(id_vars="Group", value_vars=[f"{metric} (before)", f"{metric} (after)"],
                     var_name="When", value_name=metric)
    long["When"] = long["When"].str.extract(r"\((.*)\)")[0].str.capitalize()
    fig = px.bar(long, x="Group", y=metric, color="When", barmode="group", pattern_shape="When",
                 text=long[metric].map(pct), color_discrete_sequence=[C.PALETTE[1], C.PALETTE[0]])
    fig.update_layout(yaxis_tickformat=".0%", height=400, xaxis_title=None)
    with panel():
        st.plotly_chart(fig, alt="Grouped bars comparing metric before and after mitigation")
    st.caption("Bars use both colour and pattern so the comparison is readable without colour vision.")

next_step("fair")

"""Step 3 - Explainable AI with SHAP (plus permutation check and proxy experiment)."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from trustlens import config as C
from trustlens.carbon import track
from trustlens.explain import (beeswarm_frame, compute_shap, dependence_frame, global_importance,
                               local_explanation, permutation_vs_shap, proxy_experiment,
                               to_probability)
from ui import (panel, hero, insight, kpi_row, next_step, pct, refresh_status, require,
                setup_page)

setup_page("shap")
hero("shap", "Explain decisions (XAI)",
     "See which inputs influence mortgage predictions across the test sample and for a single application. "
     "Positive SHAP values push the model score towards approval. Negative values push it towards denial.")
require("df", "tr")

tr = st.session_state.tr
name = st.session_state.model_name

if "shap" not in st.session_state or st.session_state.get("shap_model") != name:
    with st.spinner(f"Computing SHAP values for {name}..."), track(st.session_state.carbon, f"SHAP ({name})"):
        st.session_state.shap = compute_shap(tr.models[name], tr.X_test, tr.numeric, tr.categorical)
        st.session_state.shap_model = name
        st.session_state.pop("perm", None)
    refresh_status()
sr = st.session_state.shap


def fmt_value(v) -> str:
    """Readable feature values: 2 d.p., thousands separators, 'missing' for NaN."""
    if isinstance(v, (int, float, np.floating)):
        if pd.isna(v):
            return "missing"
        return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:,.2f}".rstrip("0").rstrip(".")
    return str(v)


unit = "probability" if sr.output_space == "probability" else "log-odds"
explainer_name = "LinearExplainer" if name == "Logistic Regression" else "TreeExplainer"
imp_all = global_importance(sr)
kpi_row([
    {"label": "Model explained", "value": name, "icon": "smart_toy", "tone": "brand",
     "hint": f"SHAP {explainer_name} · {unit}"},
    {"label": "Applicants explained", "value": f"{len(sr.values):,}", "icon": "groups", "tone": "blue",
     "hint": "held-out test sample"},
    {"label": "Top driver", "value": imp_all.iloc[0]["label"], "icon": "trending_up", "tone": "purple",
     "hint": f"then {imp_all.iloc[1]['label'].lower()}"},
])
insight(f"Decisions are driven mostly by <b>{imp_all.iloc[0]['label'].lower()}</b>, "
        f"<b>{imp_all.iloc[1]['label'].lower()}</b> and <b>{imp_all.iloc[2]['label'].lower()}</b>. "
        "Protected attributes are not inputs, but use the <b>Proxy experiment</b> tab to test whether "
        "another variable can stand in for race.", "info")

t_global, t_local, t_dep, t_check, t_proxy = st.tabs(
    ["Global drivers", "Single applicant", "Feature effects", "Method cross-check", "Proxy experiment"])

# ---------------------------------------------------------------------------
with t_global:
    imp = global_importance(sr)
    c1, c2 = st.columns([2, 3])
    with c1, panel():
        fig = px.bar(imp.iloc[::-1], x="mean_abs_shap", y="label", orientation="h",
                     color_discrete_sequence=[C.PALETTE[0]])
        fig.update_layout(title="Average influence (mean |SHAP|)", xaxis_title=None, yaxis_title=None, height=440)
        st.plotly_chart(fig, alt="Bar chart of mean absolute SHAP value per feature")
    with c2, panel():
        bf = beeswarm_frame(sr, top_n=8)
        order = imp["label"].head(8).tolist()
        rng = np.random.default_rng(0)
        bf["y"] = bf["feature"].map({f: i for i, f in enumerate(order[::-1])}) + rng.uniform(-0.3, 0.3, len(bf))
        fig = go.Figure(go.Scattergl(
            x=bf["shap"], y=bf["y"], mode="markers",
            marker=dict(size=4, color=bf["value_pct"], colorscale=[[0, "#0072B2"], [1, "#D55E00"]],
                        showscale=True, colorbar=dict(title="Feature<br>value", tickvals=[0, 1],
                                                      ticktext=["low", "high"]), opacity=0.6),
            text=bf["feature"] + ": " + bf["value"], hoverinfo="text+x"))
        fig.add_vline(x=0, line_color="#9AA5B1")
        fig.update_layout(title="Every applicant, every feature (beeswarm)", height=440,
                          yaxis=dict(tickvals=list(range(len(order))), ticktext=order[::-1]),
                          xaxis_title=f"SHAP value ({unit}) → towards approval")
        st.plotly_chart(fig, alt="Beeswarm plot of SHAP values coloured by feature value")
    st.caption("Left: which features matter most on average. Right: each dot is one applicant; "
               "position shows whether the feature pushed towards approval (right) or denial (left), "
               "colour shows whether the applicant's value was low (blue) or high (orange). "
               "Grey dots are categorical features.")

# ---------------------------------------------------------------------------
with t_local:
    pred = tr.models[name].predict(tr.X_test)[sr.index]
    only_denied = st.toggle("Show only applicants the model would deny", True)
    rows = np.where(pred == 0)[0] if only_denied else np.arange(len(sr.values))
    if len(rows) == 0:
        st.info("No applicants match this filter.")
    else:
        pos = st.select_slider("Choose an applicant", options=list(rows[:400]),
                               format_func=lambda i: f"Applicant #{i + 1}")
        le = local_explanation(sr, int(pos))
        score = sr.base_value + le["shap"].sum()
        p_final = to_probability(sr, score)
        thr = tr.models[name].threshold
        actual = tr.y_test.values[sr.index[pos]]
        m = st.columns(4)
        m[0].metric("Approval probability", pct(p_final))
        m[1].metric("Threshold", f"{thr:.2f}")
        m[2].metric("Model decision", "Approve" if p_final >= thr else "Deny")
        m[3].metric("Lender's actual decision", "Approved" if actual == 1 else "Denied")

        top = le.head(8)
        rest = le["shap"].iloc[8:].sum()
        labels = (["Baseline (average applicant)"]
                  + [f"{r.label} = {fmt_value(r.value)}" for r in top.itertuples()]
                  + ["All other features", "Final score"])
        # Plotly accumulates waterfall bars in array order, so keep the natural order
        # and reverse the axis instead (baseline at the top, final score at the bottom).
        fig = go.Figure(go.Waterfall(
            orientation="h", y=labels,
            measure=["absolute"] + ["relative"] * (len(top) + 1) + ["total"],
            x=[sr.base_value] + top["shap"].tolist() + [rest, 0],
            increasing=dict(marker_color="#009E73"), decreasing=dict(marker_color="#D55E00"),
            totals=dict(marker_color="#0F5C63"), connector=dict(line=dict(color="#C9D1D9"))))
        fig.add_vline(x=float(np.log(thr / (1 - thr))) if sr.output_space == "log-odds" else thr,
                      line_dash="dot", line_color="#4A5868", annotation_text="approval threshold",
                      annotation_position="top")
        fig.update_layout(title="Why this decision? (green → approval, orange → denial)", height=480,
                          xaxis_title=f"Model score ({unit})", yaxis=dict(autorange="reversed"))
        with panel():
            st.plotly_chart(fig, alt="Waterfall chart of feature contributions for one applicant")
        reasons = "; ".join(
            f"{r.label.lower()} of <b>{fmt_value(r.value)}</b> {'helped' if r.shap > 0 else 'hurt'} this application"
            for r in top.head(3).itertuples())
        insight(f"<b>In plain English:</b> {reasons}.", "good" if p_final >= thr else "warn")
        st.caption("This kind of reason statement supports an applicant's right to understand and "
                   "challenge an automated decision.")

# ---------------------------------------------------------------------------
with t_dep:
    numeric = [f for f in sr.values.columns if f in tr.numeric]
    feat = st.selectbox("Feature", numeric, format_func=lambda f: C.FEATURE_LABELS.get(f, f))
    dep = dependence_frame(sr, feat)
    fig = px.scatter(dep, x="value", y="shap", opacity=0.5, color_discrete_sequence=[C.PALETTE[0]])
    # Trend line: average SHAP within 20 equal-count bins of the feature.
    bins = dep.dropna().assign(bin=lambda d: pd.qcut(d["value"], 20, duplicates="drop"))
    trend = bins.groupby("bin", observed=True).agg(value=("value", "median"), shap=("shap", "mean"))
    fig.add_trace(go.Scatter(x=trend["value"], y=trend["shap"], mode="lines",
                             line=dict(color="#D55E00", width=3), name="Average effect"))
    fig.add_hline(y=0, line_color="#9AA5B1")
    fig.update_layout(xaxis_title=C.FEATURE_LABELS.get(feat, feat), yaxis_title=f"SHAP ({unit})", height=420)
    with panel():
        st.plotly_chart(fig, alt="Dependence plot of feature value against SHAP contribution")
    st.caption("The shape of the effect: where the line crosses zero is roughly where this feature "
               "switches from helping to hurting an application.")

# ---------------------------------------------------------------------------
with t_check:
    st.write("Permutation importance measures how much test ROC-AUC drops when a feature is shuffled. "
             "It is model-agnostic, so agreement with SHAP increases confidence in the explanation.")
    if st.button("Run cross-check", key="perm_btn", type="primary", icon=":material/compare_arrows:"):
        with st.spinner("Shuffling features..."), track(st.session_state.carbon, "Permutation importance"):
            st.session_state.perm = permutation_vs_shap(tr, name, sr)
    if "perm" in st.session_state:
        comp, rho = st.session_state.perm
        st.metric("Rank agreement (Spearman ρ)", f"{rho:.2f}",
                  help="1 = identical ranking, 0 = unrelated rankings.")
        fig = px.scatter(comp, x="SHAP rank", y="Permutation rank", text="label",
                         color_discrete_sequence=[C.PALETTE[0]])
        fig.add_trace(go.Scatter(x=[1, len(comp)], y=[1, len(comp)], mode="lines",
                                 line=dict(dash="dash", color="#9AA5B1"), name="Perfect agreement"))
        fig.update_traces(textposition="top center", selector=dict(mode="markers+text"))
        fig.update_layout(height=440, xaxis_autorange="reversed", yaxis_autorange="reversed")
        with panel():
            st.plotly_chart(fig, alt="Scatter of SHAP rank against permutation rank")
        st.caption("Points far from the diagonal deserve scrutiny - often correlated features "
                   "(e.g. loan amount and property value) share credit differently under each method.")

# ---------------------------------------------------------------------------
with t_proxy:
    st.write(f"Race is never a model input. But could a *neutral-looking* variable carry the same "
             f"information? This retrains {('XGBoost' if 'XGBoost' in tr.models else name)} with the "
             f"**share of minority residents in the applicant's census tract** added.")
    model_for_proxy = "XGBoost" if "XGBoost" in tr.models else name
    if st.button("Run proxy experiment", key="proxy_btn", type="primary", icon=":material/science:"):
        with st.spinner("Retraining with the proxy variable..."), track(st.session_state.carbon, "Proxy experiment"):
            st.session_state.proxy = proxy_experiment(st.session_state.df, tr, model_for_proxy)
    if "proxy" in st.session_state:
        px_res = st.session_state.proxy
        m = st.columns(3)
        m[0].metric("Proxy importance rank", f"#{px_res.proxy_rank} of {len(px_res.importance)}")
        m[1].metric("ROC-AUC without proxy", f"{px_res.auc_without:.3f}")
        m[2].metric("ROC-AUC with proxy", f"{px_res.auc_with:.3f}",
                    delta=f"{px_res.auc_with - px_res.auc_without:+.3f}")
        c1, c2 = st.columns(2)
        c1.markdown("**Average area minority share by race group**")
        c1.dataframe(px_res.proxy_by_group, hide_index=True)
        c2.markdown("**Model approval rate by race group**")
        c2.dataframe(px_res.approval_by_group.style.format({"With proxy": "{:.1%}", "Without proxy": "{:.1%}"}),
                     hide_index=True)
        ab = px_res.approval_by_group.set_index("Group").drop(index="Not available", errors="ignore")
        if "Without proxy" in ab:
            gap_without = ab["Without proxy"].max() - ab["Without proxy"].min()
            gap_with = ab["With proxy"].max() - ab["With proxy"].min()
            st.metric("Largest approval-rate gap between race groups", f"{gap_with:.1%} with proxy",
                      delta=f"{gap_with - gap_without:+.1%} vs without", delta_color="inverse")
        st.caption("If the proxy differs sharply between groups and changes approval rates, the model can "
                   "discriminate indirectly - the mechanism behind historical 'redlining'. Removing the "
                   "protected attribute alone does not guarantee fairness.")

next_step("shap")

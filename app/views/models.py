"""Step 2 - train, compare and calibrate classifiers."""

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from trustlens.carbon import track
from trustlens.train import MODEL_NAMES, train_models
from ui import (panel, empty_state, hero, insight, kpi_row, next_step, refresh_status, require, reset_from,
                setup_page)

setup_page("tr")
hero("tr", "Train & compare models",
     "Three class-balanced classifiers predict whether an application is approved. Instead of a fixed "
     "0.5 cut-off, each model's approval threshold is chosen to minimise the real business cost of mistakes.")
require("df")

with panel():
    st.markdown("**Training settings**")
    c1, c2, c3 = st.columns([2.6, 2.2, 1.3], gap="large")
    models = c1.multiselect("Models", MODEL_NAMES, default=MODEL_NAMES)
    cost = c2.slider("A wrong approval costs ... × a wrong denial", 1.0, 10.0, 5.0, 0.5,
                     help="Approving an applicant the lender would deny risks a credit loss; denying one it "
                          "would approve loses business. The default 5× is an assumption - justify or test it.")
    tune = c3.toggle("Tune XGBoost", False, help="Randomised hyper-parameter search. Slower, more CO2.")
    run = st.button("Train models", type="primary", icon=":material/model_training:", disabled=not models)

if run:
    reset_from("tr")
    bar = st.progress(0.0, "Starting...")
    with track(st.session_state.carbon, "Train & compare models"):
        tr = train_models(st.session_state.df, models=models, cost_false_approval=cost,
                          tune_xgboost=tune, progress=lambda f, msg: bar.progress(f, msg))
    bar.empty()
    st.session_state.tr = tr
    st.session_state.model_name = tr.best_name
    st.toast("Models trained", icon="✅")
    refresh_status()

if "tr" not in st.session_state:
    empty_state("No models yet", "Pick your settings and click <b>Train models</b>. It takes about 20-40 seconds.",
                "model_training")
    st.stop()

tr = st.session_state.tr
lb = tr.leaderboard
best = lb.iloc[0]

choice = st.segmented_control("Model to audit in the next steps", list(tr.models),
                              default=st.session_state.get("model_name", tr.best_name))
choice = choice or tr.best_name
if choice != st.session_state.get("model_name"):
    st.session_state.model_name = choice
    reset_from("shap")
    refresh_status()
m = tr.models[choice]

kpi_row([
    {"label": "ROC-AUC", "value": f"{m.metrics['ROC-AUC']:.3f}", "icon": "show_chart", "tone": "blue",
     "hint": f"CV {m.cv_auc_mean:.3f} ± {m.cv_auc_std:.3f}"},
    {"label": "Denials caught", "value": f"{m.metrics['Recall (denied)']:.0%}", "icon": "target",
     "tone": "amber", "hint": "recall on the denied class"},
    {"label": "Balanced accuracy", "value": f"{m.metrics['Balanced accuracy']:.3f}", "icon": "balance",
     "tone": "brand", "hint": "fair to both classes"},
    {"label": "Approval threshold", "value": f"{m.threshold:.2f}", "icon": "tune", "tone": "purple",
     "hint": f"cost-optimal at {tr.cost_false_approval:g}:1"},
])
insight(f"<b>{best['Model']}</b> has the lowest validation cost "
        f"({best['Validation business cost']:.3f} per application). "
        f"You are auditing <b>{choice}</b>.", "good" if choice == best["Model"] else "info")

t1, t2, t3 = st.tabs(["Leaderboard", "Curves", "Confusion matrix"])
with t1:
    st.dataframe(
        lb.style.format({c: "{:.3f}" for c in lb.columns if c != "Model"})
          .highlight_min(subset=["Validation business cost"], color="#E3F5EE")
          .highlight_max(subset=["ROC-AUC", "Balanced accuracy"], color="#E3F5EE"),
        hide_index=True)
    st.caption("Sorted by validation cost. All other evaluation metrics use the held-out test set (except CV). 'Denied' is the class "
               "of interest for PR-AUC, F1 and recall.")
with t2:
    c1, c2 = st.columns(2)
    with c1, panel():
        fig = go.Figure()
        for name in tr.models:
            pts = tr.roc_points(name)
            fig.add_trace(go.Scatter(x=pts.fpr, y=pts.tpr, mode="lines",
                                     name=f"{name} ({tr.models[name].metrics['ROC-AUC']:.3f})",
                                     line=dict(width=3.5 if name == choice else 1.5)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance",
                                 line=dict(dash="dash", color="#9AA5B1")))
        fig.update_layout(title="ROC curves", xaxis_title="False positive rate",
                          yaxis_title="True positive rate", height=400)
        st.plotly_chart(fig, alt="ROC curves for each trained model")
    with c2, panel():
        fig = px.area(m.cost_curve, x="threshold", y="avg_cost", color_discrete_sequence=["#0E7C7B"])
        fig.add_vline(x=m.threshold, line_dash="dash", line_color="#D55E00",
                      annotation_text=f"chosen {m.threshold:.2f}", annotation_position="top")
        fig.update_layout(title=f"Choosing the threshold · {choice}", xaxis_title="Approval threshold",
                          yaxis_title="Avg cost per application", height=400)
        st.plotly_chart(fig, alt="Expected business cost against approval threshold")
    st.caption("Left: how well each model ranks approvals above denials. Right: validation-set cost at each "
               "threshold; the dashed line marks the minimum used in all later steps.")
with t3:
    cm = tr.confusion(choice)
    c1, c2 = st.columns([3, 2], vertical_alignment="center")
    with c1, panel():
        labels = ["Denied", "Approved"]
        fig = px.imshow(cm, x=[f"Model: {l}" for l in labels], y=[f"Lender: {l}" for l in labels],
                        text_auto=",", color_continuous_scale=["#F1F5F8", "#0E7C7B"], aspect="auto")
        fig.update_traces(textfont_size=18)
        fig.update_layout(title=f"Confusion matrix · {choice}", height=340, coloraxis_showscale=False)
        st.plotly_chart(fig, alt="Confusion matrix of predicted versus actual decisions")
    with c2:
        kpi_row([{"label": "Wrong approvals", "value": f"{cm[0, 1]:,}", "icon": "report", "tone": "red",
                  "hint": f"of {cm[0].sum():,} lender denials"}])
        kpi_row([{"label": "Wrong denials", "value": f"{cm[1, 0]:,}", "icon": "person_off", "tone": "amber",
                  "hint": f"of {cm[1].sum():,} lender approvals"}])
    rep = tr.class_report(choice)
    st.dataframe(rep.style.format({c: "{:.3f}" for c in ("Precision", "Recall", "F1-score")}), hide_index=True)
    st.caption("Per-class precision, recall and F1 on the held-out test set at the chosen threshold. "
               "Support is the number of test applications in each class.")

next_step("tr")

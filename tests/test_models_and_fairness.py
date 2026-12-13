"""Models, explanations, fairness and clustering behave sensibly end to end."""
import numpy as np

from trustlens.explain import compute_shap, global_importance, local_explanation, to_probability
from trustlens.fairness import audit, mitigate
from trustlens.report import build_report
from trustlens.segments import segment
from trustlens.train import choose_threshold


def test_models_beat_chance(trained):
    for m in trained.models.values():
        assert m.metrics["ROC-AUC"] > 0.6


def test_threshold_minimises_cost():
    y = np.array([0, 0, 1, 1, 1, 1])
    p = np.array([0.1, 0.4, 0.5, 0.7, 0.8, 0.9])
    t, curve = choose_threshold(y, p, cost_false_approval=5)
    assert curve["avg_cost"].min() == curve.loc[curve["threshold"] == t, "avg_cost"].iloc[0]
    assert 0.4 < t <= 0.5          # must deny both 0s without denying the 1s


def test_shap_values_add_up_to_model_output(trained):
    m = trained.models["XGBoost"]
    sr = compute_shap(m, trained.X_test, trained.numeric, trained.categorical, max_rows=200)
    row = 0
    le = local_explanation(sr, row)
    p_shap = to_probability(sr, sr.base_value + le["shap"].sum())
    p_model = m.pipeline.predict_proba(trained.X_test.iloc[[sr.index[row]]])[:, 1][0]
    assert abs(p_shap - p_model) < 1e-3
    assert len(global_importance(sr)) == len(trained.numeric) + len(trained.categorical)


def test_audit_detects_planted_bias(trained):
    # The synthetic generator penalises Black and Hispanic applicants.
    m = trained.models["XGBoost"]
    a = audit(trained.y_test, m.predict(trained.X_test), trained.s_test["race_group"], "race_group")
    rates = a.by_group.set_index("Group")["Approval rate"]
    assert rates["White"] > rates["Black"]


def test_mitigation_returns_two_methods(trained):
    base, mits = mitigate(trained, "Logistic Regression", "sex_group", "Demographic parity", min_count=50)
    assert len(mits) == 2
    assert all(len(mt.y_pred) == base.by_group["Applications"].sum() for mt in mits)


def test_segments_are_profiled(trained):
    m = trained.models["XGBoost"]
    sr = compute_shap(m, trained.X_test, trained.numeric, trained.categorical, max_rows=400)
    pred = m.predict(trained.X_test)[sr.index]
    seg = segment(sr, trained.y_test.values[sr.index], pred,
                  trained.s_test.iloc[sr.index].reset_index(drop=True), k=3, projection="PCA")
    assert seg.profiles["Applicants"].sum() == 400
    assert len(seg.profiles) == 3


def test_report_marks_missing_stages():
    md = build_report({"source": "test"})
    assert "has not been run" in md


def test_classification_metrics_are_reported_and_consistent(trained):
    from sklearn.metrics import precision_score
    for name, m in trained.models.items():
        for key in ("Accuracy", "Precision (denied)", "Recall (denied)", "F1 (denied)", "Macro F1", "ROC-AUC"):
            assert 0.0 <= m.metrics[key] <= 1.0, (name, key)
        pred = (m.proba_test >= m.threshold).astype(int)
        assert abs(m.metrics["Precision (denied)"]
                   - precision_score(trained.y_test, pred, pos_label=0, zero_division=0)) < 1e-12
        p, r = m.metrics["Precision (denied)"], m.metrics["Recall (denied)"]
        if p + r > 0:
            assert abs(m.metrics["F1 (denied)"] - 2 * p * r / (p + r)) < 1e-9


def test_class_report_matches_confusion_matrix(trained):
    name = trained.best_name
    cm = trained.confusion(name)
    rep = trained.class_report(name).set_index("Class")
    assert rep.loc["Denied", "Support"] == cm[0].sum()
    assert rep.loc["Approved", "Support"] == cm[1].sum()
    assert abs(rep.loc["Denied", "Precision"] - cm[0, 0] / max(cm[:, 0].sum(), 1)) < 1e-9

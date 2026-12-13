"""
Advanced feature: fairness auditing and bias mitigation with Fairlearn.

Vocabulary (positive outcome = APPROVED):
* Approval (selection) rate   - share of a group the model approves.
* False denial rate (FNR)  - applications approved by the lender
                                 whom the model would deny.
* False approval rate (FPR)   - applicants the lender denied whom the model approves.
* Demographic parity diff     - largest gap in approval rate between groups.
* Disparate impact ratio      - lowest approval rate / highest approval rate.
                                 The US "four-fifths rule" flags ratios below 0.8.
* Equalised odds diff         - largest gap in error rates (TPR or FPR) between groups.

Mitigation methods compared:
1. ThresholdOptimizer (post-processing, Hardt, Price & Srebro, 2016):
   keeps the trained model but learns group-specific thresholds.
   It needs the sensitive attribute AT DECISION TIME - a legal problem in
   many jurisdictions, which is itself an important discussion point.
2. ExponentiatedGradient (in-processing, Agarwal et al., 2018):
   retrains a model under a fairness constraint by re-weighting the data.
   The final model does not need the sensitive attribute at decision time.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from fairlearn.metrics import (MetricFrame, demographic_parity_difference,
                               demographic_parity_ratio, equalized_odds_difference,
                               false_negative_rate, false_positive_rate, selection_rate)
from fairlearn.postprocessing import ThresholdOptimizer
from fairlearn.reductions import DemographicParity, EqualizedOdds, ExponentiatedGradient
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from . import config as C
from .train import TrainResult

FOUR_FIFTHS = 0.8

CONSTRAINTS = {
    "Demographic parity": ("demographic_parity", DemographicParity),
    "Equalised odds": ("equalized_odds", EqualizedOdds),
}


class _Float64Proba(ClassifierMixin, BaseEstimator):
    """
    Thin wrapper around an already-fitted pipeline that returns float64
    probabilities. XGBoost returns float32, which recent pandas versions
    refuse to mix with float64 inside Fairlearn's ThresholdOptimizer.
    """

    def __init__(self, pipeline):
        self.pipeline = pipeline

    def __sklearn_is_fitted__(self) -> bool:     # tells sklearn/Fairlearn it is pre-fitted
        return True

    @property
    def classes_(self):
        return self.pipeline.classes_

    def fit(self, X, y=None):
        return self

    def predict_proba(self, X):
        return np.asarray(self.pipeline.predict_proba(X), dtype=np.float64)

    def predict(self, X):
        return self.pipeline.predict(X)


# ---------------------------------------------------------------------------
# Auditing
# ---------------------------------------------------------------------------
def valid_groups(sensitive: pd.Series, min_count: int = 30,
                 exclude: tuple[str, ...] = ("Not available",)) -> pd.Series:
    """Boolean mask: rows whose group is large enough to audit reliably."""
    counts = sensitive.value_counts()
    keep = counts[(counts >= min_count) & (~counts.index.isin(exclude))].index
    return sensitive.isin(keep)


def common_groups(tr: TrainResult, attribute: str, min_count: int = 30,
                  exclude: tuple[str, ...] = ("Not available",)) -> list[str]:
    """Groups with at least `min_count` rows in train, validation AND test."""
    sets = []
    for s in (tr.s_train[attribute], tr.s_val[attribute], tr.s_test[attribute]):
        sets.append(set(s[valid_groups(s, min_count, exclude)].unique()))
    return sorted(set.intersection(*sets))


@dataclass
class Audit:
    by_group: pd.DataFrame
    summary: dict
    attribute: str

    @property
    def rating(self) -> tuple[str, str]:
        """Traffic-light rating anchored on the four-fifths rule."""
        r = self.summary["Disparate impact ratio"]
        if r >= 0.9:
            return "green", "Low disparity"
        if r >= FOUR_FIFTHS:
            return "amber", "Moderate disparity - monitor"
        return "red", "Fails the four-fifths rule - investigate"


def audit(y_true, y_pred, sensitive: pd.Series, attribute: str) -> Audit:
    """Group-level metrics plus headline disparity numbers."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    mf = MetricFrame(
        metrics={"Applications": lambda yt, yp: len(yt),
                 "Approval rate": selection_rate,
                 "False denial rate": false_negative_rate,
                 "False approval rate": false_positive_rate,
                 "Accuracy": accuracy_score},
        y_true=y_true, y_pred=y_pred, sensitive_features=sensitive)
    by_group = mf.by_group.reset_index().rename(columns={mf.by_group.index.name or "sensitive_feature_0": "Group"})
    by_group.columns = ["Group"] + list(by_group.columns[1:])
    by_group["Applications"] = by_group["Applications"].astype(int)
    summary = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced accuracy": balanced_accuracy_score(y_true, y_pred),
        "Demographic parity diff": demographic_parity_difference(y_true, y_pred, sensitive_features=sensitive),
        "Disparate impact ratio": demographic_parity_ratio(y_true, y_pred, sensitive_features=sensitive),
        "Equalised odds diff": equalized_odds_difference(y_true, y_pred, sensitive_features=sensitive),
        "False denial gap": float(mf.difference()["False denial rate"]),
    }
    return Audit(by_group.sort_values("Approval rate", ascending=False), summary, attribute)


# ---------------------------------------------------------------------------
# Mitigation
# ---------------------------------------------------------------------------
@dataclass
class MitigationResult:
    name: str
    audit: Audit
    y_pred: np.ndarray
    seconds: float
    note: str


def mitigate(tr: TrainResult, model_name: str, attribute: str, constraint: str = "Equalised odds",
             min_count: int = 100, eg_max_rows: int = 20_000) -> tuple[Audit, list[MitigationResult]]:
    """
    Compare the original model with two Fairlearn mitigations.

    Returns (baseline audit, [ThresholdOptimizer result, ExponentiatedGradient result]),
    all evaluated on the same held-out test rows.
    """
    to_constraint, eg_constraint_cls = CONSTRAINTS[constraint]
    base = tr.models[model_name]

    # Only audit groups that are large enough in EVERY split to give stable
    # numbers (tiny groups make fairness metrics swing wildly by chance).
    groups = common_groups(tr, attribute, min_count)
    if len(groups) < 2:
        raise ValueError("At least two groups must meet the minimum size in every split")
    mask_val = tr.s_val[attribute].isin(groups).values
    mask_test = tr.s_test[attribute].isin(groups).values
    X_val, y_val, s_val = tr.X_val[mask_val], tr.y_val[mask_val], tr.s_val[attribute][mask_val]
    X_test, y_test, s_test = tr.X_test[mask_test], tr.y_test[mask_test], tr.s_test[attribute][mask_test]

    baseline_pred = base.predict(X_test)
    baseline = audit(y_test, baseline_pred, s_test, attribute)
    results: list[MitigationResult] = []

    # 1) Post-processing: group-specific thresholds on the existing model.
    start = time.perf_counter()
    to = ThresholdOptimizer(estimator=_Float64Proba(base.pipeline), constraints=to_constraint,
                            objective="balanced_accuracy_score", prefit=True,
                            predict_method="predict_proba")
    to.fit(X_val, y_val, sensitive_features=s_val)
    pred_to = to.predict(X_test, sensitive_features=s_test, random_state=C.RANDOM_STATE)
    results.append(MitigationResult(
        "ThresholdOptimizer (post-processing)", audit(y_test, pred_to, s_test, attribute), pred_to,
        time.perf_counter() - start,
        "Uses the sensitive attribute at decision time - may be unlawful in production."))

    # 2) In-processing: retrain under a fairness constraint.
    #    Pipelines don't forward sample_weight, so we pre-transform features once
    #    and let ExponentiatedGradient re-weight a plain estimator.
    start = time.perf_counter()
    prep = base.pipeline.named_steps["prep"]
    s_train = tr.s_train[attribute]
    m_train = s_train.isin(groups).values
    Xt = prep.transform(tr.X_train[m_train])
    yt, st = tr.y_train[m_train].values, s_train[m_train].values
    if len(yt) > eg_max_rows:
        idx = np.random.default_rng(C.RANDOM_STATE).choice(len(yt), eg_max_rows, replace=False)
        Xt, yt, st = Xt[idx], yt[idx], st[idx]
    estimator = _eg_base_estimator(base)
    eg = ExponentiatedGradient(estimator, constraints=eg_constraint_cls(), eps=0.02, max_iter=40)
    eg.fit(Xt, yt, sensitive_features=st)
    pred_eg = eg.predict(prep.transform(X_test), random_state=C.RANDOM_STATE)
    results.append(MitigationResult(
        "ExponentiatedGradient (in-processing)", audit(y_test, pred_eg, s_test, attribute), pred_eg,
        time.perf_counter() - start,
        "Uses logistic regression fitted under a fairness constraint; no sensitive attribute needed at prediction time."))
    return baseline, results


def _eg_base_estimator(base_result):
    """A fast, weight-aware estimator for ExponentiatedGradient's repeated fits."""
    model = base_result.pipeline.named_steps["model"]
    if isinstance(model, LogisticRegression):
        return clone(model)
    # Tree ensembles are refit dozens of times inside EG - a logistic model keeps
    # this interactive on a laptop. Swap in clone(model) for higher accuracy.
    return LogisticRegression(max_iter=2000, class_weight="balanced")


def tradeoff_table(baseline: Audit, mitigations: list[MitigationResult], model_name: str) -> pd.DataFrame:
    """One row per approach: accuracy vs fairness."""
    rows = [{"Approach": f"Original ({model_name})", **baseline.summary}]
    rows += [{"Approach": m.name, **m.audit.summary} for m in mitigations]
    return pd.DataFrame(rows)

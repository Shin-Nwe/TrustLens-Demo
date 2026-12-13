"""
Classification: train, compare and calibrate loan-approval models.

Design decisions (worth being able to explain in the Q&A):
* 60/20/20 train / validation / test split, stratified on the outcome.
  - train      -> fit the models
  - validation -> choose the decision threshold & fit fairness post-processing
  - test       -> report final, untouched performance
* Denials are the minority class, so every model is class-weighted.
* The decision threshold is NOT fixed at 0.5. It minimises an explicit
  business cost: approving an applicant the lender would have denied
  ("false approval") is usually far more expensive than wrongly denying
  ("false denial"). The cost ratio is a parameter the user controls.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from . import config as C

MODEL_NAMES = ["Logistic Regression", "Random Forest", "XGBoost"]


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def build_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    """Impute + scale numbers, impute + one-hot encode categories."""
    num = Pipeline([("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, numeric), ("cat", cat, categorical)],
                             verbose_feature_names_out=True)


def make_estimator(name: str, y_train: pd.Series):
    """Return an un-fitted, class-balanced estimator."""
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=2000, class_weight="balanced")
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=250, max_depth=12, min_samples_leaf=5,
                                      class_weight="balanced_subsample", n_jobs=-1,
                                      random_state=C.RANDOM_STATE)
    if name == "XGBoost":
        # scale_pos_weight = negatives / positives re-balances approve (1) vs deny (0)
        spw = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
        return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                             subsample=0.9, colsample_bytree=0.9, scale_pos_weight=spw,
                             eval_metric="logloss", n_jobs=-1, random_state=C.RANDOM_STATE)
    raise ValueError(f"Unknown model: {name}")


XGB_SEARCH_SPACE = {
    "model__max_depth": [3, 4, 5, 6],
    "model__learning_rate": [0.03, 0.05, 0.1],
    "model__n_estimators": [200, 300, 500],
    "model__min_child_weight": [1, 3, 5],
    "model__subsample": [0.8, 0.9, 1.0],
}


def choose_threshold(y_true, proba, cost_false_approval: float = 5.0,
                     cost_false_denial: float = 1.0) -> tuple[float, pd.DataFrame]:
    """
    Pick the approval threshold that minimises average business cost.

    Applicant is approved when P(approve) >= threshold.
    * false approval = truly denied (y=0) but model approves
    * false denial   = truly approved (y=1) but model denies
    """
    y_true = np.asarray(y_true)
    rows = []
    for t in np.round(np.arange(0.05, 0.96, 0.01), 2):
        pred = (proba >= t).astype(int)
        fa = int(((pred == 1) & (y_true == 0)).sum())
        fd = int(((pred == 0) & (y_true == 1)).sum())
        rows.append((t, fa, fd, (fa * cost_false_approval + fd * cost_false_denial) / len(y_true)))
    curve = pd.DataFrame(rows, columns=["threshold", "false_approvals", "false_denials", "avg_cost"])
    best = float(curve.loc[curve["avg_cost"].idxmin(), "threshold"])
    return best, curve


def evaluate(y_true, proba, threshold: float, cost_fa: float, cost_fd: float) -> dict:
    """Test-set metrics. 'Denied' (y=0) is treated as the class of interest."""
    pred = (proba >= threshold).astype(int)
    y_true = np.asarray(y_true)
    fa = ((pred == 1) & (y_true == 0)).sum()
    fd = ((pred == 0) & (y_true == 1)).sum()
    return {
        "ROC-AUC": roc_auc_score(y_true, proba),
        "PR-AUC (denied)": average_precision_score(1 - y_true, 1 - proba),
        "Accuracy": accuracy_score(y_true, pred),
        "Balanced accuracy": balanced_accuracy_score(y_true, pred),
        # Precision (denied): of the applications the model denies, the share the lender also denied.
        "Precision (denied)": precision_score(y_true, pred, pos_label=0, zero_division=0),
        "Recall (denied)": recall_score(y_true, pred, pos_label=0, zero_division=0),
        "F1 (denied)": f1_score(y_true, pred, pos_label=0, zero_division=0),
        # Macro F1 averages the F1 of both classes equally, so the large approved class cannot dominate.
        "Macro F1": f1_score(y_true, pred, average="macro", zero_division=0),
        "Avg business cost": (fa * cost_fa + fd * cost_fd) / len(y_true),
    }


# ---------------------------------------------------------------------------
# Results containers
# ---------------------------------------------------------------------------
@dataclass
class ModelResult:
    name: str
    pipeline: Pipeline
    threshold: float
    metrics: dict
    proba_test: np.ndarray
    proba_val: np.ndarray
    cost_curve: pd.DataFrame
    cv_auc_mean: float
    cv_auc_std: float
    fit_seconds: float
    best_params: dict = field(default_factory=dict)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.pipeline.predict_proba(X)[:, 1] >= self.threshold).astype(int)


@dataclass
class TrainResult:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    s_train: pd.DataFrame     # sensitive attributes, aligned with X_train
    s_val: pd.DataFrame       # sensitive attributes, aligned with X_val
    s_test: pd.DataFrame      # sensitive attributes, aligned with X_test
    numeric: list[str]
    categorical: list[str]
    models: dict[str, ModelResult]
    cost_false_approval: float
    cost_false_denial: float

    @property
    def leaderboard(self) -> pd.DataFrame:
        rows = []
        for m in self.models.values():
            rows.append({"Model": m.name, "CV ROC-AUC": m.cv_auc_mean,
                         "CV std": m.cv_auc_std, **m.metrics,
                         "Validation business cost": m.cost_curve["avg_cost"].min(),
                         "Threshold": m.threshold, "Fit time (s)": m.fit_seconds})
        return pd.DataFrame(rows).sort_values("Validation business cost", kind="stable").reset_index(drop=True)

    @property
    def best_name(self) -> str:
        return self.leaderboard.iloc[0]["Model"]

    def roc_points(self, name: str) -> pd.DataFrame:
        fpr, tpr, _ = roc_curve(self.y_test, self.models[name].proba_test)
        return pd.DataFrame({"fpr": fpr, "tpr": tpr})

    def class_report(self, name: str) -> pd.DataFrame:
        """Per-class precision, recall, F1 and support on the test set (scikit-learn report)."""
        m = self.models[name]
        pred = (m.proba_test >= m.threshold).astype(int)
        rep = classification_report(self.y_test, pred, labels=[0, 1], target_names=["Denied", "Approved"],
                                    output_dict=True, zero_division=0)
        df = pd.DataFrame(rep).T.drop(index="accuracy", errors="ignore")
        df["support"] = df["support"].astype(int)
        return df.rename(columns=str.capitalize).reset_index(names="Class")

    def confusion(self, name: str) -> np.ndarray:
        m = self.models[name]
        return confusion_matrix(self.y_test, (m.proba_test >= m.threshold).astype(int), labels=[0, 1])


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def train_models(df: pd.DataFrame, models: list[str] | None = None,
                 cost_false_approval: float = 5.0, cost_false_denial: float = 1.0,
                 tune_xgboost: bool = False, include_proxy: bool = False,
                 random_state: int = C.RANDOM_STATE, progress=None) -> TrainResult:
    """
    Train and compare classifiers on a cleaned TrustLens table.

    `progress` is an optional callback(fraction, message) used by the UI.
    """
    models = models or MODEL_NAMES
    numeric = [c for c in C.NUMERIC_FEATURES if c in df.columns]
    if include_proxy and C.PROXY_FEATURE in df.columns:
        numeric = numeric + [C.PROXY_FEATURE]
    categorical = [c for c in C.CATEGORICAL_FEATURES if c in df.columns]
    sensitive = [c for c in C.SENSITIVE_ATTRIBUTES if c in df.columns]

    X = df[numeric + categorical]
    y = df[C.TARGET].astype(int)
    S = df[sensitive]

    # 60 / 20 / 20 stratified split
    X_tmp, X_test, y_tmp, y_test, S_tmp, S_test = train_test_split(
        X, y, S, test_size=0.2, stratify=y, random_state=random_state)
    X_train, X_val, y_train, y_val, S_train, S_val = train_test_split(
        X_tmp, y_tmp, S_tmp, test_size=0.25, stratify=y_tmp, random_state=random_state)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    results: dict[str, ModelResult] = {}

    for i, name in enumerate(models):
        if progress:
            progress(i / len(models), f"Training {name}...")
        pipe = Pipeline([("prep", build_preprocessor(numeric, categorical)),
                         ("model", make_estimator(name, y_train))])
        start = time.perf_counter()
        best_params: dict = {}
        if name == "XGBoost" and tune_xgboost:
            search = RandomizedSearchCV(pipe, XGB_SEARCH_SPACE, n_iter=10, cv=3,
                                        scoring="roc_auc", random_state=random_state, n_jobs=1)
            search.fit(X_train, y_train)
            pipe, best_params = search.best_estimator_, search.best_params_
        else:
            pipe.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start

        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
        proba_val = pipe.predict_proba(X_val)[:, 1]
        proba_test = pipe.predict_proba(X_test)[:, 1]
        threshold, curve = choose_threshold(y_val, proba_val, cost_false_approval, cost_false_denial)
        metrics = evaluate(y_test, proba_test, threshold, cost_false_approval, cost_false_denial)

        results[name] = ModelResult(name, pipe, threshold, metrics, proba_test, proba_val, curve,
                                    float(cv_scores.mean()), float(cv_scores.std()),
                                    fit_seconds, best_params)
    if progress:
        progress(1.0, "Done")

    # Reset indices so X, y and sensitive attributes line up positionally everywhere.
    r = lambda d: d.reset_index(drop=True)  # noqa: E731
    return TrainResult(r(X_train), r(X_val), r(X_test), r(y_train), r(y_val), r(y_test),
                       r(S_train), r(S_val), r(S_test),
                       numeric, categorical, results, cost_false_approval, cost_false_denial)

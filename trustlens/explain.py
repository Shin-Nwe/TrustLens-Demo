"""
Explainable AI (XAI): why does the model approve or deny?

* SHAP (SHapley Additive exPlanations) gives every feature a signed
  contribution for every applicant. Contributions add up to the model's
  output (log-odds for trees / linear models), relative to a base value.
* One-hot columns are summed back to their original feature so that
  "Loan type" is one row, not four.
* Permutation importance is a second, model-agnostic method. Comparing the
  two rankings is a sanity check: where they disagree (often for correlated
  features) we should be cautious about over-interpreting either.
* The proxy experiment shows how a "neutral" neighbourhood variable can
  carry information about race.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance

from . import config as C
from .train import ModelResult, TrainResult, train_models


@dataclass
class ShapResult:
    values: pd.DataFrame          # (n, original features) grouped SHAP values
    X_raw: pd.DataFrame           # the same rows, original (human-readable) values
    base_value: float             # model output when no feature information is known
    output_space: str             # "log-odds" or "probability"
    model_name: str
    index: np.ndarray             # positions of these rows in the source X (for alignment)


def _original_feature(transformed: str, numeric: list[str], categorical: list[str]) -> str:
    """Map 'num__dti' -> 'dti' and 'cat__loan_type_FHA' -> 'loan_type'."""
    name = transformed.split("__", 1)[1]
    if transformed.startswith("num__"):
        return name
    for feat in sorted(categorical, key=len, reverse=True):   # longest prefix first
        if name.startswith(feat + "_"):
            return feat
    return name


def compute_shap(result: ModelResult, X: pd.DataFrame, numeric: list[str],
                 categorical: list[str], max_rows: int = 1500,
                 random_state: int = C.RANDOM_STATE) -> ShapResult:
    """Compute SHAP values for a fitted pipeline on (a sample of) X."""
    X_s = X.sample(min(max_rows, len(X)), random_state=random_state) if len(X) > max_rows else X
    prep, model = result.pipeline.named_steps["prep"], result.pipeline.named_steps["model"]
    Xt = prep.transform(X_s)
    names = prep.get_feature_names_out()

    if result.name == "Logistic Regression":
        explainer = shap.LinearExplainer(model, Xt)
        sv = explainer(Xt)
    else:
        explainer = shap.TreeExplainer(model)
        sv = explainer(Xt, check_additivity=False)

    values = sv.values
    base = sv.base_values
    if values.ndim == 3:                    # Random Forest: (n, features, classes)
        values, base = values[:, :, 1], base[:, 1]
    base_value = float(np.mean(base))
    output_space = "probability" if result.name == "Random Forest" else "log-odds"

    # Sum one-hot columns back into their original feature.
    raw = pd.DataFrame(values, columns=names)
    mapping = {n: _original_feature(n, numeric, categorical) for n in names}
    grouped = raw.T.groupby(mapping).sum().T
    grouped = grouped[[c for c in numeric + categorical if c in grouped.columns]]
    return ShapResult(grouped.reset_index(drop=True), X_s.reset_index(drop=True),
                      base_value, output_space, result.name, X_s.index.to_numpy())


def global_importance(sr: ShapResult) -> pd.DataFrame:
    """Mean |SHAP| per feature: the average size of each feature's influence."""
    imp = sr.values.abs().mean().sort_values(ascending=False)
    return pd.DataFrame({"feature": imp.index,
                         "label": [C.FEATURE_LABELS.get(f, f) for f in imp.index],
                         "mean_abs_shap": imp.values})


def beeswarm_frame(sr: ShapResult, top_n: int = 10) -> pd.DataFrame:
    """Long-format data for a beeswarm: one point per applicant per feature."""
    top = global_importance(sr)["feature"].head(top_n).tolist()
    frames = []
    for f in top:
        raw = sr.X_raw[f]
        if pd.api.types.is_numeric_dtype(raw):
            colour = raw.rank(pct=True)          # 0 = low value, 1 = high value
        else:
            colour = pd.Series(np.nan, index=raw.index)
        frames.append(pd.DataFrame({"feature": C.FEATURE_LABELS.get(f, f),
                                    "shap": sr.values[f], "value_pct": colour,
                                    "value": raw.astype(str)}))
    return pd.concat(frames, ignore_index=True)


def local_explanation(sr: ShapResult, row: int) -> pd.DataFrame:
    """Signed contributions for one applicant, largest first."""
    contrib = sr.values.iloc[row]
    df = pd.DataFrame({"feature": contrib.index,
                       "label": [C.FEATURE_LABELS.get(f, f) for f in contrib.index],
                       "value": [sr.X_raw.iloc[row][f] for f in contrib.index],
                       "shap": contrib.values})
    return df.reindex(df["shap"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def to_probability(sr: ShapResult, logit_or_prob: float) -> float:
    """Convert a model output into an approval probability for display."""
    if sr.output_space == "probability":
        return float(logit_or_prob)
    return float(1 / (1 + np.exp(-logit_or_prob)))


def dependence_frame(sr: ShapResult, feature: str) -> pd.DataFrame:
    """Feature value vs its SHAP contribution - shows the *shape* of the effect."""
    return pd.DataFrame({"value": sr.X_raw[feature], "shap": sr.values[feature]})


def permutation_vs_shap(tr: TrainResult, model_name: str, sr: ShapResult,
                        n_repeats: int = 5, max_rows: int = 2000) -> tuple[pd.DataFrame, float]:
    """
    Compare SHAP ranking with permutation importance (drop in ROC-AUC when a
    feature is shuffled). Returns the comparison table and Spearman rank correlation.
    """
    X, y = tr.X_test, tr.y_test
    if len(X) > max_rows:
        idx = X.sample(max_rows, random_state=C.RANDOM_STATE).index
        X, y = X.loc[idx], y.loc[idx]
    pi = permutation_importance(tr.models[model_name].pipeline, X, y, scoring="roc_auc",
                                n_repeats=n_repeats, random_state=C.RANDOM_STATE, n_jobs=1)
    perm = pd.Series(pi.importances_mean, index=X.columns, name="permutation")
    shap_imp = global_importance(sr).set_index("feature")["mean_abs_shap"].rename("shap")
    comp = pd.concat([shap_imp, perm], axis=1).fillna(0)
    comp["SHAP rank"] = comp["shap"].rank(ascending=False).astype(int)
    comp["Permutation rank"] = comp["permutation"].rank(ascending=False).astype(int)
    comp["label"] = [C.FEATURE_LABELS.get(f, f) for f in comp.index]
    rho = float(spearmanr(comp["shap"], comp["permutation"]).statistic)
    return comp.sort_values("SHAP rank").reset_index(names="feature"), rho


@dataclass
class ProxyResult:
    importance: pd.DataFrame      # SHAP importance with the proxy included
    proxy_rank: int
    proxy_by_group: pd.DataFrame  # average proxy value per race group
    auc_without: float
    auc_with: float
    approval_by_group: pd.DataFrame


def proxy_experiment(df: pd.DataFrame, base: TrainResult, model_name: str = "XGBoost") -> ProxyResult:
    """
    Retrain one model WITH the neighbourhood minority-share variable and show
    (a) how important it becomes and (b) how strongly it tracks race.
    Race itself is never given to the model - yet the model can partly
    'see' it through this proxy. This is the mechanism behind redlining.
    """
    tr_proxy = train_models(df, models=[model_name], include_proxy=True,
                            cost_false_approval=base.cost_false_approval,
                            cost_false_denial=base.cost_false_denial)
    m = tr_proxy.models[model_name]
    sr = compute_shap(m, tr_proxy.X_test, tr_proxy.numeric, tr_proxy.categorical, max_rows=1000)
    imp = global_importance(sr)
    rank = int(imp.index[imp["feature"] == C.PROXY_FEATURE][0]) + 1
    by_group = (df.groupby("race_group")[C.PROXY_FEATURE].mean()
                  .sort_values(ascending=False).round(1).reset_index())
    by_group.columns = ["Group", "Avg area minority population (%)"]

    before = base.models[model_name].predict(base.X_test) if model_name in base.models else None
    after = m.predict(tr_proxy.X_test)
    appr = pd.DataFrame({"Group": tr_proxy.s_test["race_group"], "With proxy": after})
    if before is not None:
        appr["Without proxy"] = before
    appr = appr.groupby("Group").mean().round(3).reset_index()
    auc_without = base.models[model_name].metrics["ROC-AUC"] if model_name in base.models else float("nan")
    return ProxyResult(imp, rank, by_group, auc_without, m.metrics["ROC-AUC"], appr)

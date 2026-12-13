"""
Clustering: find groups of applicants the model reasons about in the same way.

Why cluster SHAP values instead of the raw data?
* Raw-feature clusters group *similar applicants*.
* SHAP-space clusters group applicants whose *decisions were driven by the
  same reasons* (e.g. "denied mainly because of high DTI"). That is what
  you need to find systematic failure modes and to explain them to a lender.

Each cluster is profiled by size, actual vs predicted denial rate, error
rates and its demographic make-up, which links clustering back to fairness.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from . import config as C
from .explain import ShapResult


@dataclass
class SegmentResult:
    labels: np.ndarray
    embedding: pd.DataFrame          # 2-D coordinates for plotting
    silhouette_by_k: pd.DataFrame    # empty for HDBSCAN
    profiles: pd.DataFrame
    composition: pd.DataFrame        # cluster x group share
    method: str
    k: int
    silhouette: float


def choose_k(values: np.ndarray, k_range=range(2, 9), random_state: int = C.RANDOM_STATE) -> pd.DataFrame:
    """Silhouette score for each K - higher means tighter, better-separated clusters."""
    rows = []
    sample = values if len(values) <= 3000 else values[
        np.random.default_rng(random_state).choice(len(values), 3000, replace=False)]
    for k in k_range:
        labels = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit_predict(sample)
        rows.append((k, silhouette_score(sample, labels)))
    return pd.DataFrame(rows, columns=["k", "silhouette"])


def embed_2d(values: np.ndarray, method: str = "UMAP", random_state: int = C.RANDOM_STATE) -> pd.DataFrame:
    """Project SHAP space to 2-D for plotting (UMAP if available, else PCA)."""
    if method == "UMAP":
        try:
            import umap  # imported lazily: it is slow to import
            xy = umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.1,
                           random_state=random_state).fit_transform(values)
            return pd.DataFrame(xy, columns=["x", "y"])
        except Exception:  # pragma: no cover - fall back gracefully
            pass
    xy = PCA(n_components=2, random_state=random_state).fit_transform(values)
    return pd.DataFrame(xy, columns=["x", "y"])


def describe_cluster(mean_shap: pd.Series, n: int = 2) -> str:
    """Plain-English summary from the strongest average contributions."""
    s = mean_shap.sort_values()
    neg = [C.FEATURE_LABELS.get(f, f) for f, v in s.head(n).items() if v < 0]
    pos = [C.FEATURE_LABELS.get(f, f) for f, v in s.tail(n)[::-1].items() if v > 0]
    parts = []
    if neg:
        parts.append("pushed towards denial by " + " and ".join(neg).lower())
    if pos:
        parts.append("pushed towards approval by " + " and ".join(pos).lower())
    return "; ".join(parts).capitalize() if parts else "No dominant driver"


def segment(sr: ShapResult, y_true: pd.Series, y_pred: np.ndarray, sensitive: pd.DataFrame,
            method: str = "K-Means", k: int | None = None, projection: str = "UMAP",
            random_state: int = C.RANDOM_STATE) -> SegmentResult:
    """
    Cluster the SHAP matrix and profile each cluster.

    y_true / y_pred / sensitive must be aligned row-by-row with sr.values.
    """
    values = sr.values.to_numpy()
    sil_table = pd.DataFrame(columns=["k", "silhouette"])

    if method == "K-Means":
        if k is None:
            sil_table = choose_k(values, random_state=random_state)
            k = int(sil_table.loc[sil_table["silhouette"].idxmax(), "k"])
        labels = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit_predict(values)
    elif method == "HDBSCAN":
        # Density-based: finds the number of clusters itself and marks outliers as -1.
        labels = HDBSCAN(min_cluster_size=max(30, len(values) // 40)).fit_predict(values)
        k = int(len(set(labels)) - (1 if -1 in labels else 0))
    else:
        raise ValueError(method)

    valid = labels >= 0
    sil = float(silhouette_score(values[valid], labels[valid])) if len(set(labels[valid])) > 1 else float("nan")
    emb = embed_2d(values, projection, random_state)

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rows = []
    for c in sorted(set(labels)):
        m = labels == c
        lender_approved = m & (y_true == 1)
        rows.append({
            "Cluster": "Outliers" if c == -1 else f"Segment {c + 1}",
            "Applicants": int(m.sum()),
            "Share": float(m.mean()),
            "Actual denial rate": float(1 - y_true[m].mean()),
            "Predicted denial rate": float(1 - y_pred[m].mean()),
            "Error rate": float((y_true[m] != y_pred[m]).mean()),
            "False denial rate": float((y_pred[lender_approved] == 0).mean()) if lender_approved.any() else np.nan,
            "Main drivers": describe_cluster(sr.values[m].mean()),
        })
    profiles = pd.DataFrame(rows)

    names = np.where(labels == -1, "Outliers", np.char.add("Segment ", (labels + 1).astype(str)))
    comp_frames = []
    for attr in sensitive.columns:
        ct = pd.crosstab(names, sensitive[attr].values, normalize="index")
        ct.columns = [f"{C.SENSITIVE_ATTRIBUTES.get(attr, attr)}: {g}" for g in ct.columns]
        comp_frames.append(ct)
    composition = pd.concat(comp_frames, axis=1)

    return SegmentResult(labels, emb, sil_table, profiles, composition, method, k, sil)

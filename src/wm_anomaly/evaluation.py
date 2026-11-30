"""Objective-2 evaluation: grouped-CV LightGBM and clustering metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, normalized_mutual_info_score, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from .scores import TYPE_NAMES


def lgbm_grouped_cv(X, y, groups, n_splits=5, seed=0, **kw):
    """5-fold CV, grouped by episode (all windows of an episode share a fold) and stratified by
    class (shuffled with ``seed``). Returns dict(macro_f1, bal_acc, cm, pred)."""
    import lightgbm as lgb

    X = np.asarray(X)
    y = np.asarray(y)
    pred = np.zeros_like(y)
    params = dict(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=5,
                  class_weight="balanced", random_state=seed, verbose=-1, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8)
    params.update(kw)
    for tr, te in StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(X, y, groups):
        clf = lgb.LGBMClassifier(**params).fit(X[tr], y[tr])
        pred[te] = clf.predict(X[te])
    labels = sorted(np.unique(y))
    return {
        "macro_f1": f1_score(y, pred, average="macro"),
        "bal_acc": balanced_accuracy_score(y, pred),
        "cm": pd.DataFrame(confusion_matrix(y, pred, labels=labels),
                           index=[f"true_{TYPE_NAMES[l]}" for l in labels],
                           columns=[f"pred_{TYPE_NAMES[l]}" for l in labels]),
        "pred": pred,
    }


def clustering_report(X, y, k=None, seed=0):
    """KMeans and GMM on standardised features; ARI / NMI vs true type, silhouette."""
    Xs = StandardScaler().fit_transform(np.nan_to_num(np.asarray(X)))
    k = k or len(np.unique(y))
    out = {}
    km = KMeans(k, n_init=10, random_state=seed).fit_predict(Xs)
    gm = GaussianMixture(k, covariance_type="diag", random_state=seed, n_init=3).fit_predict(Xs)
    for nm, lab in [("kmeans", km), ("gmm", gm)]:
        out[nm] = {"ARI": adjusted_rand_score(y, lab), "NMI": normalized_mutual_info_score(y, lab),
                   "silhouette": silhouette_score(Xs, lab) if len(set(lab)) > 1 else np.nan}
    df = pd.DataFrame(out).T
    df.attrs["silhouette_true"] = silhouette_score(Xs, y)
    return df


def feature_table(feats: dict, y, groups, **kw):
    """CV + clustering for several named feature matrices; one summary row each."""
    rows = []
    for name, X in feats.items():
        cv = lgbm_grouped_cv(X, y, groups, **kw)
        cl = clustering_report(X, y)
        rows.append({"features": name, "macro_F1": cv["macro_f1"], "bal_acc": cv["bal_acc"],
                     "kmeans_ARI": cl.loc["kmeans", "ARI"], "kmeans_NMI": cl.loc["kmeans", "NMI"],
                     "gmm_ARI": cl.loc["gmm", "ARI"], "gmm_NMI": cl.loc["gmm", "NMI"],
                     "silhouette_true": cl.attrs["silhouette_true"]})
    return pd.DataFrame(rows).set_index("features")


def umap_embed(X, seed=0):
    import umap

    Xs = StandardScaler().fit_transform(np.nan_to_num(np.asarray(X)))
    return umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=seed).fit_transform(Xs)

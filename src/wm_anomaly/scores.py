"""Surprise baseline and Objective-1 evaluation (loss, AUROC, AP, per-type)."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

TYPE_NAMES = {0: "clean", 1: "teleport", 2: "colour", 3: "rotation", 4: "occluder"}


def surprise(e: np.ndarray) -> np.ndarray:
    """|e_t| = ||z_t - z_hat_t||_2.  e: (N,192) -> (N,)"""
    return np.linalg.norm(e, axis=-1)


def surprise_window_features(E: np.ndarray) -> np.ndarray:
    """Small vector of surprise scores for Objective 2.

    E: (N, K, 192) residuals e_{t-K+1..t} (K=2 for a 5-frame window: the predictor
    needs 3 context frames, so only e_{t-1} and e_t exist).
    Returns [|e_{t-K+1}|, ..., |e_t|, last/mean-prev, cos(e_t, e_{t-1}), max]
    """
    n = np.linalg.norm(E, axis=-1)
    cos = (E[:, -1] * E[:, -2]).sum(-1) / (n[:, -1] * n[:, -2] + 1e-9)
    ratio = n[:, -1] / (n[:, :-1].mean(-1) + 1e-9)
    return np.column_stack([n, ratio, cos, n.max(-1)])


class MinMaxNormalizer:
    """Global min-max to [0,1], bounds fitted on a calibration split (clipped)."""

    def fit(self, x):
        self.lo, self.hi = float(np.nanmin(x)), float(np.nanmax(x))
        return self

    def transform(self, x):
        return np.clip((np.asarray(x) - self.lo) / (self.hi - self.lo + 1e-12), 0, 1)


def objective1_loss(phi_bar, A):
    """Mean of (phi_bar - A)^2 (the PDF's sum divided by n, comparable across set sizes)."""
    return float(np.mean((np.asarray(phi_bar) - np.asarray(A)) ** 2))


def objective1_report(phi, A_type, cal_phi=None, name="phi"):
    """phi: (N,) raw score; A_type in {0..4}. Binary A = (type>0).

    Returns dict: L (global min-max, bounds from ``cal_phi`` if given else phi),
    L_rank (rank-normalised) and L_rank_norm (rescaled so perfect=0, random=1), AUROC, AP, and per-type AUROC (type vs clean).
    """
    phi = np.asarray(phi, float)
    A_type = np.asarray(A_type)
    A = (A_type > 0).astype(float)
    nz = MinMaxNormalizer().fit(phi if cal_phi is None else cal_phi)
    ranks = (rankdata(phi, method="average") - 1) / (len(phi) - 1)  # ties share their mean rank
    rep = {
        "name": name,
        "L": objective1_loss(nz.transform(phi), A),
        "L_rank": objective1_loss(ranks, A),
        "L_rank_norm": normalised_rank_loss(objective1_loss(ranks, A), rank_loss_references(A)),
        "AUROC": roc_auc_score(A, phi),
        "AP": average_precision_score(A, phi),
    }
    for k, nm in TYPE_NAMES.items():
        if k == 0:
            continue
        m = (A_type == 0) | (A_type == k)
        rep[f"AUROC_{nm}"] = roc_auc_score(A_type[m] > 0, phi[m])
    return rep


def rank_loss_references(A):
    """Reference values of L_rank = mean((rank - A)^2) for the labels ``A`` (0/1).

    perfect : every anomalous window ranked above every clean one (best possible, strict ranks)
    constant: a constant score (all ranks tie at 1/2)
    random  : expectation over random orderings, exactly (2N-1) / (6(N-1))
    """
    A = np.asarray(A, float)
    N = len(A)
    r_perfect = np.empty(N)
    r_perfect[np.argsort(A, kind="stable")] = np.arange(N) / (N - 1)
    return {"perfect": objective1_loss(r_perfect, A),
            "constant": objective1_loss(np.full(N, 0.5), A),
            "random": (2 * N - 1) / (6 * (N - 1))}


def normalised_rank_loss(L_rank, refs):
    """L~_rank = (L_rank - perfect) / (random - perfect): 0 = perfect ordering, 1 = random."""
    return (L_rank - refs["perfect"]) / (refs["random"] - refs["perfect"])

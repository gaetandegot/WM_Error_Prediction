"""Causal, per-timestep GEOPHYS signals (Interno et al., arXiv:2606.20707).

The paper scores a whole video from the geometry of its frame-embedding trajectory.
Here the same signals are computed on a short *causal window* of features ending at
time t, so that phi_t = phi(z_{t-W+1}, ..., z_t). Formulas follow the official
``geophys/signals.py`` (gram_signals); only the windowing is our adaptation.

Window of W frames -> W-1 steps v, W-2 angles theta, W-3 accelerations a.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-9
SIGNALS = ["speedstd", "speedcv", "curv", "angcons", "accel", "prederr", "ar"]
# headline signals of the paper (descriptor Phi_temp)
PAPER_SIGNALS = ["speedstd", "curv", "angcons", "accel", "ar"]


def _ar_residual(g: np.ndarray, H: int) -> float:
    """Residual of the AR(H) fit z_{u+1} ~ sum_k alpha_k z_{u-k} (Gram form, ridge)."""
    t = g.shape[0]
    if t < H + 3:
        return np.nan
    A = np.zeros((H, H))
    b = np.zeros(H)
    c = 0.0
    n = 0
    for u in range(H, t - 1):
        hi = np.arange(u - H + 1, u + 1)
        A += g[np.ix_(hi, hi)]
        b += g[hi, u + 1]
        c += g[u + 1, u + 1]
        n += 1
    try:
        al = np.linalg.solve(A + 1e-6 * np.trace(A) / H * np.eye(H), b)
    except np.linalg.LinAlgError:
        return np.nan
    return max((c - 2 * b @ al + al @ A @ al) / n, 0.0)


def window_signals(X: np.ndarray, ar_order: int | None = None) -> dict:
    """X: (N, W, d) windows of features -> dict signal -> (N,)."""
    X = np.asarray(X, dtype=np.float64)
    N, W, _ = X.shape
    v = np.diff(X, axis=1)  # (N,W-1,d)
    sq = (v**2).sum(-1)
    s = np.sqrt(sq)
    dot = (v[:, :-1] * v[:, 1:]).sum(-1)
    cos = dot / (s[:, :-1] * s[:, 1:] + EPS)
    ang = np.arccos(np.clip(cos, -1 + 1e-7, 1 - 1e-7))  # (N,W-2)
    a2 = sq[:, 1:] - 2 * dot + sq[:, :-1]
    an = np.sqrt(np.clip(a2, 0, None))
    out = {
        "speedstd": s.std(-1),
        "speedcv": s.std(-1) / (s.mean(-1) + EPS),
        "curv": ang.mean(-1),
        "angcons": ang.std(-1),
        "accel": a2.mean(-1),
        "prederr": (an / (s[:, :-1] + EPS)).mean(-1),
    }
    H = ar_order if ar_order is not None else min(3, W - 3)
    ar = np.full(N, np.nan)
    if H >= 1:
        for i in range(N):
            ar[i] = _ar_residual(X[i] @ X[i].T, H)
    out["ar"] = ar
    return out


def last_step_signals(X: np.ndarray) -> dict:
    """Instantaneous (last-step) quantities: where an anomaly lands in the window.

    These localise the event (a teleport = a large last step) rather than summarise
    the window, and are used as extra features for Objective 2.
    """
    X = np.asarray(X, dtype=np.float64)
    v = np.diff(X, axis=1)
    s = np.linalg.norm(v, axis=-1)
    last = s[:, -1]
    prev = s[:, :-1].mean(-1)
    cos = (v[:, -1] * v[:, -2]).sum(-1) / (s[:, -1] * s[:, -2] + EPS)
    return {
        "last_speed": last,
        "last_speed_ratio": last / (prev + EPS),
        "last_angle": np.arccos(np.clip(cos, -1 + 1e-7, 1 - 1e-7)),
        "last_accel": np.linalg.norm(v[:, -1] - v[:, -2], axis=-1),
    }


class PercentileCalibrator:
    """Map each raw signal to its percentile among clean calibration windows.

    The paper's ``rate`` is the mean of per-signal percentiles of a reference set.
    """

    def __init__(self, signals=PAPER_SIGNALS):
        self.signals = list(signals)
        self.ref = {}

    def fit(self, sig: dict):
        for k in self.signals:
            self.ref[k] = np.sort(sig[k][~np.isnan(sig[k])])
        return self

    def transform(self, sig: dict) -> dict:
        out = {}
        for k in self.signals:
            r = self.ref[k]
            p = np.searchsorted(r, sig[k], side="right") / len(r)
            out[k] = np.where(np.isnan(sig[k]), 0.5, p)
        out["rate"] = np.mean([out[k] for k in self.signals], axis=0)
        return out

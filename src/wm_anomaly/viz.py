"""Plot helpers shared by the notebooks."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .scores import TYPE_NAMES

COLORS = {0: "#6b7280", 1: "#d62728", 2: "#2ca02c", 3: "#1f77b4", 4: "#9467bd"}


def frame_strip(frames, title=None, labels=None, ax_size=2.2):
    """Show a row of frames (T,H,W,3)."""
    T = len(frames)
    fig, axs = plt.subplots(1, T, figsize=(ax_size * T, ax_size + 0.3))
    for i, ax in enumerate(np.atleast_1d(axs)):
        ax.imshow(frames[i])
        ax.axis("off")
        if labels is not None:
            ax.set_title(labels[i], fontsize=9)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def anomaly_gallery(windows: dict, ax_size=2.0):
    """windows: {type_id: frames (5,H,W,3)}; one row per type, last frame is the anomalous one."""
    n = len(windows)
    T = len(next(iter(windows.values())))
    fig, axs = plt.subplots(n, T, figsize=(ax_size * T, ax_size * n))
    for r, (k, fr) in enumerate(windows.items()):
        for c in range(T):
            ax = axs[r, c]
            ax.imshow(fr[c])
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(TYPE_NAMES[k], fontsize=10)
            if c == T - 1:
                for sp in ax.spines.values():
                    sp.set_edgecolor("red" if k else "gray")
                    sp.set_linewidth(2.5)
            ax.set_title(f"t-{T - 1 - c}" if c < T - 1 else "t (onset)" if k else "t", fontsize=8)
    fig.tight_layout()
    return fig


def score_by_type(score, A_type, title="", ax=None, log=False):
    """Strip/box plot of a score grouped by anomaly type."""
    ax = ax or plt.subplots(figsize=(6, 3.2))[1]
    types = sorted(np.unique(A_type))
    data = [np.asarray(score)[np.asarray(A_type) == k] for k in types]
    bp = ax.boxplot(data, labels=[TYPE_NAMES[k] for k in types], showfliers=False, patch_artist=True)
    for patch, k in zip(bp["boxes"], types):
        patch.set_facecolor(COLORS[k])
        patch.set_alpha(0.5)
    for i, (k, d) in enumerate(zip(types, data)):
        ax.scatter(np.random.default_rng(0).normal(i + 1, 0.06, len(d)), d, s=6, color=COLORS[k], alpha=0.5)
    if log:
        ax.set_yscale("log")
    ax.set_title(title)
    return ax


def scatter2d(emb, labels, title="", ax=None):
    ax = ax or plt.subplots(figsize=(5, 4.5))[1]
    for k in sorted(np.unique(labels)):
        m = np.asarray(labels) == k
        ax.scatter(emb[m, 0], emb[m, 1], s=10, color=COLORS[k], label=TYPE_NAMES[k], alpha=0.7)
    ax.legend(fontsize=7, markerscale=1.5)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    return ax

"""Expert PushT dataset access (HDF5, one row per env step) and action normalisation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (registers the Blosc filter used by the pixels column)
import numpy as np

FRAMESKIP = 5


def default_h5(name="pusht_expert_train") -> Path:
    from stable_worldmodel.data import get_cache_dir

    return Path(get_cache_dir(None, sub_folder="datasets")) / f"{name}.h5"


@dataclass
class Episode:
    idx: int
    state: np.ndarray  # (L,7) [agent xy, block xy, block angle, agent vel]
    action: np.ndarray  # (L,2) raw env actions (one per env step)
    pixels: np.ndarray | None = None  # (L,H,W,3) uint8 (only if requested)

    @property
    def n_frames(self) -> int:
        return (len(self.action) - 1) // FRAMESKIP + 1


class ExpertData:
    """Thin h5py reader over pusht_expert_train.h5."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else default_h5()
        self.f = h5py.File(self.path, "r", rdcc_nbytes=64 * 1024 * 1024)
        self.lengths = self.f["ep_len"][:]
        self.offsets = self.f["ep_offset"][:]
        self.columns = [k for k in self.f.keys() if k not in ("ep_len", "ep_offset")]

    def __len__(self):
        return len(self.lengths)

    def episode(self, i: int, pixels=False) -> Episode:
        a, b = int(self.offsets[i]), int(self.offsets[i] + self.lengths[i])
        ep = Episode(
            idx=i,
            state=self.f["state"][a:b].astype(np.float64),
            action=self.f["action"][a:b].astype(np.float64),
        )
        if pixels:
            ep.pixels = self.f["pixels"][a:b]
        return ep

    def all_actions(self) -> np.ndarray:
        return self.f["action"][:].astype(np.float64)


class ActionScaler:
    """z-score of the 2-D env action with dataset statistics (as in eval.py)."""

    def __init__(self, actions: np.ndarray):
        m = np.isfinite(actions).all(1)
        self.mean = actions[m].mean(0)
        self.std = actions[m].std(0) + 1e-8

    def transform(self, a):
        return (a - self.mean) / self.std

    def inverse(self, a):
        return a * self.std + self.mean

    def block10(self, raw_actions: np.ndarray) -> np.ndarray:
        """(K*5, 2) raw env actions -> (K, 10) normalised frameskip-blocks."""
        return self.transform(raw_actions).reshape(-1, FRAMESKIP * 2)


def split_episodes(n: int, n_cal=0.25, seed=0):
    """Random split of episode indices into (calibration, test) by episode."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    k = int(n * n_cal)
    return perm[:k], perm[k:]

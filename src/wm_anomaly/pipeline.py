"""Build / cache the shared evaluation set used by both notebooks."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .data import ActionScaler, ExpertData, split_episodes
from .model import load_lewm
from .rollout import CEMConfig, generate_dataset, process_windows

def _data_dir() -> Path:
    """Cache dir for generated eval sets (outside the repo: lives next to the datasets)."""
    from stable_worldmodel.data import get_cache_dir

    return Path(get_cache_dir(None, sub_folder="anomaly_eval"))


def build_eval_set(model=None, n_episodes=400, seed=0, policy="replay", cem: CEMConfig | None = None,
                   cache: str | None = None, force=False, data: ExpertData | None = None,
                   scaler: ActionScaler | None = None, chunk=100):
    """Return dict of arrays (one row per window; 2 windows per episode: clean + anomalous).

    Keys: z, patch6, patch12 (N,8,192); E (N,5,192) residuals e_{t-4..t}; type (N,) in 0..4;
    episode (N,); split (N,) 'cal'/'test'; t0 (N,); states (N,8,7).
    """
    cache = Path(cache or _data_dir() / f"eval_{policy}_{n_episodes}_s{seed}.npz")
    if cache.exists() and not force:
        return dict(np.load(cache, allow_pickle=False))
    model = model or load_lewm()
    data = data or ExpertData()
    scaler = scaler or ActionScaler(data.all_actions())
    rng = np.random.default_rng(seed)
    ep_ids = rng.choice(len(data), size=n_episodes, replace=False)
    types = np.resize(rng.permutation([1, 2, 3, 4]), n_episodes)
    types = rng.permutation(types)
    cal, test = split_episodes(n_episodes, 0.25, seed)
    split_of = np.empty(n_episodes, dtype="<U4")
    split_of[cal], split_of[test] = "cal", "test"
    out = {k: [] for k in ["z", "patch6", "patch12", "E", "acts_norm"]}
    meta = {"type": [], "episode": [], "split": [], "t0": [], "states": []}
    for a in range(0, n_episodes, chunk):
        sl = slice(a, a + chunk)
        wins = generate_dataset(model, scaler, data, ep_ids[sl], types[sl], seed=seed + a,
                                policy=policy, cem=cem)
        res = process_windows(model, scaler, wins)
        for k in out:
            out[k].append(res[k])
        pos = {int(e): i for i, e in enumerate(ep_ids)}
        for w in wins:
            meta["type"].append(w["type"])
            meta["episode"].append(w["episode"])
            meta["split"].append(split_of[pos[w["episode"]]])
            meta["t0"].append(w["t0"])
            meta["states"].append(w["states"])
    res = {k: np.concatenate(v) for k, v in out.items()}
    res.update({k: np.asarray(v) for k, v in meta.items()})
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **res)
    return res

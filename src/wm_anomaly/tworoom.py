"""TwoRoom anomaly pipeline (parallel to the PushT data/rollout/pipeline modules).

Same protocol as PushT, on the frozen ``quentinll/lewm-tworooms`` backbone and the
``tworoom.h5`` expert set. The agent is a small coloured dot moving in a two-room maze,
so the PushT ``teleport``/``colour``/``occluder`` anomalies port directly but there is no
block orientation: the types used here are **1 teleport (agent), 2 colour (agent),
4 occluder** (ids chosen to reuse ``scores.TYPE_NAMES`` / ``viz`` colours; no rotation).

Only the env-specific parts live here; encoding, residuals, GEOPHYS signals and the
metrics are the shared, env-agnostic code (``model.encode``, ``rollout.process_windows``,
``geophys``, ``scores``, ``evaluation``).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch

from . import anomalies as A
from .data import ActionScaler
from .rollout import W, process_windows

FRAMESKIP = 5
TR_TYPES = (1, 2, 4)                       # teleport, colour, occluder
# agent is red [255,0,0]; target green, wall black, bg white -> unseen agent colours
UNSEEN_AGENT = np.array(
    [[0, 0, 255], [250, 140, 0], [160, 30, 200], [0, 200, 200], [240, 220, 0], [255, 0, 255]],
    dtype=np.uint8,
)


def default_h5() -> Path:
    from stable_worldmodel.data import get_cache_dir

    return Path(get_cache_dir(None, sub_folder="datasets")) / "tworoom.h5"


def make_env(resolution: int = 224):
    import gymnasium as gym
    import stable_worldmodel  # noqa: F401  (registers swm/TwoRoom-v1)

    return gym.make("swm/TwoRoom-v1", render_mode="rgb_array")


@dataclass
class TREpisode:
    idx: int
    pos_agent: np.ndarray   # (L,2) agent position per env step
    pos_target: np.ndarray  # (L,2) target position (constant within an episode)
    action: np.ndarray      # (L,2) raw env actions (one per env step)
    pixels: np.ndarray | None = None  # (L,224,224,3) uint8, recorded frames (only if requested)

    @property
    def n_frames(self) -> int:
        return (len(self.action) - 1) // FRAMESKIP + 1


class TwoRoomData:
    """Thin h5py reader over tworoom.h5 (one row per env step)."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else default_h5()
        self.f = h5py.File(self.path, "r", rdcc_nbytes=64 * 1024 * 1024)
        self.lengths = self.f["ep_len"][:]
        self.offsets = self.f["ep_offset"][:]

    def __len__(self):
        return len(self.lengths)

    def episode(self, i: int, pixels=False) -> TREpisode:
        a, b = int(self.offsets[i]), int(self.offsets[i] + self.lengths[i])
        ep = TREpisode(
            idx=i,
            pos_agent=self.f["pos_agent"][a:b].astype(np.float64),
            pos_target=self.f["pos_target"][a:b].astype(np.float64),
            action=self.f["action"][a:b].astype(np.float64),
        )
        if pixels:
            ep.pixels = self.f["pixels"][a:b]
        return ep

    def all_actions(self, n: int = 300000) -> np.ndarray:
        return self.f["action"][:n].astype(np.float64)


# ---------------- anomaly injectors (agent dot) ----------------

def teleport_agent(u, rng, min_dist=120.0):
    """Move the agent dot to a random far-away spot; physics continues."""
    old = u.agent_position.cpu().numpy().astype(np.float64)
    new = old
    for _ in range(200):
        cand = rng.uniform(20, 204, size=2)
        if np.linalg.norm(cand - old) >= min_dist:
            new = cand
            break
    u.agent_position = torch.tensor(new, dtype=torch.float32)
    return {"type": 1, "from": old.tolist(), "to": np.asarray(new).tolist()}


def colour_agent(u, rng):
    """Recolour the agent dot with an unseen colour; takes effect at the next render."""
    col = UNSEEN_AGENT[rng.integers(len(UNSEEN_AGENT))]
    u.variation_space.set_value({"agent.color": col})
    return {"type": 2, "rgb": col.tolist()}


def inject(u, atype: int, rng):
    if atype == 1:
        return teleport_agent(u, rng)
    if atype == 2:
        return colour_agent(u, rng)
    return {}


# ---------------- window generation ----------------

def run_window(env, ep: TREpisode, atype: int, t0: int, rng):
    """Simulate one window ending at model-frame t0 (t0 >= W). Only frame t0 is anomalous.

    Returns dict(frames (W,224,224,3) uint8, actions (W-1,10) raw env-action blocks,
    states (W,2) agent positions, type, t0, info).
    """
    u = env.unwrapped
    env.reset(seed=int(ep.idx), options={"state": ep.pos_agent[0], "target_state": ep.pos_target[0]})
    first = t0 - W + 1
    frames, states, blocks = {}, {}, {}
    for k in range(t0):                      # k = model frame; execute block k after rendering frame k
        if k >= first:
            frames[k] = u.render()
            states[k] = u.agent_position.cpu().numpy().astype(np.float64)
        raw = ep.action[k * FRAMESKIP : (k + 1) * FRAMESKIP]
        blocks[k] = np.asarray(raw)
        for a_env in raw:
            env.step(np.asarray(a_env, dtype=np.float32))
    info = inject(u, atype, rng)             # anomalous (or clean) frame t0
    img = u.render()
    img, info2 = A.finish_frame(img, 4 if atype == 4 else 0, rng)  # occluder patch (type 4)
    info.update(info2)
    frames[t0] = img
    states[t0] = u.agent_position.cpu().numpy().astype(np.float64)
    ks = list(range(first, t0 + 1))
    return {
        "frames": np.stack([frames[k] for k in ks]),
        "actions": np.stack([blocks[k].reshape(10) for k in ks[:-1]]),
        "states": np.stack([states[k] for k in ks]),
        "type": atype, "t0": t0, "info": info,
    }


def generate_dataset(data: TwoRoomData, ep_ids, per_ep_types, seed=0, progress=True):
    """For each episode: one clean window + one anomalous window (type from ``per_ep_types``)."""
    env = make_env()
    rng = np.random.default_rng(seed)
    wins = []
    it = list(zip(ep_ids, per_ep_types))
    if progress:
        from tqdm.auto import tqdm

        it = tqdm(it)
    for ei, atype in it:
        ep = data.episode(int(ei))
        nf = ep.n_frames
        if nf - 1 < W + 1:
            continue
        t0 = int(rng.integers(W + 1, nf))
        tc = int(rng.integers(W, t0))
        for typ, t in ((0, tc), (int(atype), t0)):
            w = run_window(env, ep, typ, t, rng)
            w["episode"] = int(ei)
            wins.append(w)
    env.close()
    return wins


def build_eval_set(model=None, n_episodes=400, seed=0, cache: str | None = None, force=False,
                   data: TwoRoomData | None = None, scaler: ActionScaler | None = None):
    """Return dict of arrays (2 windows per episode: clean + anomalous), cached to disk.

    Keys: z, patch6, patch12 (N,W,192); E (N,5,192) residuals; type (N,) in {0,1,2,4};
    episode, split ('cal'/'test'), t0, states (N,W,2).
    """
    from .model import load_lewm

    cache = Path(cache or (Path("/Data/nadine.hc") / f"eval_tworoom_{n_episodes}_s{seed}.npz"))
    if cache.exists() and not force:
        return dict(np.load(cache, allow_pickle=False))
    model = model or load_lewm("quentinll/lewm-tworooms")
    data = data or TwoRoomData()
    scaler = scaler or ActionScaler(data.all_actions())
    rng = np.random.default_rng(seed)
    ep_ids = rng.choice(len(data), size=n_episodes, replace=False)
    types = np.resize(rng.permutation(TR_TYPES), n_episodes)
    types = rng.permutation(types)
    perm = rng.permutation(n_episodes)
    k = int(n_episodes * 0.25)
    split_of = np.array(["test"] * n_episodes, dtype="<U4")
    split_of[perm[:k]] = "cal"
    pos = {int(e): i for i, e in enumerate(ep_ids)}

    wins = generate_dataset(data, ep_ids, types, seed=seed)
    res = process_windows(model, scaler, wins, patch_layers=(6, 12))
    out = {k: res[k] for k in ["z", "patch6", "patch12", "E", "acts_norm"]}
    out["type"] = np.array([w["type"] for w in wins])
    out["episode"] = np.array([w["episode"] for w in wins])
    out["split"] = np.array([split_of[pos[w["episode"]]] for w in wins])
    out["t0"] = np.array([w["t0"] for w in wins])
    out["states"] = np.stack([w["states"] for w in wins])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return out


def anomaly_examples(data: TwoRoomData, episode: int, t0: int, seed=0, window=5) -> dict:
    """{type_id: frames (window,224,224,3)} for the same episode/onset: clean + each anomaly.

    For the gallery figure (clean then teleport / colour / occluder at the same onset t0).
    """
    env = make_env()
    ep = data.episode(episode)
    out = {}
    for typ in (0,) + TR_TYPES:
        w = run_window(env, ep, typ, t0, np.random.default_rng(seed))
        out[typ] = w["frames"][-window:]
    env.close()
    return out

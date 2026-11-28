"""Window generation: replay expert actions in the simulator and inject an anomaly.

A *window* is W=8 consecutive model frames (frameskip 5 env steps each) ending at t0,
the anomaly onset: only frame t0 is anomalous. The last 5 frames are z_{t-4..t}; the
extra frames allow the longer-window GEOPHYS ablation. Nothing after t0 is simulated or
scored. ``policy="replay"`` replays recorded expert actions; ``policy="cem"`` replays
until frame t0-5 and lets LeWM + CEM plan the actions from there (towards the episode
goal), i.e. realistic closed-loop behaviour.
"""
from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch

from . import anomalies as A
from .data import FRAMESKIP, ActionScaler, Episode, ExpertData
from .model import encode

W = 8  # stored window length (frames t0-7 .. t0)
CEM_START = 5  # CEM drives the actions from frame t0-5 on
N_RES = 5  # residuals e_{t-4..t} (each needs 3 context frames)


def make_env(resolution: int = 224):
    import stable_worldmodel  # noqa: F401  (registers swm/PushT-v1)

    return gym.make("swm/PushT-v1", render_mode="rgb_array", resolution=resolution)


def _reset(env, ep: Episode, seed=0):
    env.reset(seed=seed, options={"state": ep.state[0], "goal_state": ep.state[-1]})
    return env.unwrapped


@dataclass
class CEMConfig:
    horizon: int = 4  # model steps (blocks of 5 env actions) planned ahead
    n_samples: int = 200
    n_iters: int = 6
    topk: int = 20
    init_std: float = 1.0  # in normalised action units


@torch.no_grad()
def cem_plan(model, z_ctx, a_ctx, z_goal, cfg: CEMConfig, rng):
    """Plan the next model-step action block with CEM in latent space.

    z_ctx: (n<=3,192) latents of the last frames; a_ctx: (n-1,10) the (normalised)
    blocks executed between them; z_goal: (192,) goal latent. Returns (10,) normalised.
    """
    dev = model.device
    S, h = cfg.n_samples, cfg.horizon
    mu = torch.zeros(h, 10, device=dev)
    sd = torch.full((h, 10), cfg.init_std, device=dev)
    z0 = torch.from_numpy(np.asarray(z_ctx)).float().to(dev)
    past = torch.from_numpy(np.asarray(a_ctx)).float().to(dev).reshape(-1, 10)
    zg = torch.from_numpy(z_goal).float().to(dev)
    g = torch.Generator(device=dev).manual_seed(int(rng.integers(1 << 31)))
    lim = 3.0  # clip in normalised units
    for _ in range(cfg.n_iters):
        cand = (mu + sd * torch.randn(S, h, 10, device=dev, generator=g)).clamp(-lim, lim)
        zs = z0[None].expand(S, -1, -1).clone()
        acts = past[None].expand(S, -1, -1).clone()
        for j in range(h):
            acts = torch.cat([acts, cand[:, j : j + 1]], 1)
            n = min(3, zs.shape[1])
            nxt = model.predict(zs[:, -n:], model.action_encoder(acts[:, -n:]))[:, -1]
            zs = torch.cat([zs, nxt[:, None]], 1)
        cost = ((zs[:, -1] - zg) ** 2).sum(-1)
        elite = cand[cost.topk(cfg.topk, largest=False).indices]
        mu, sd = elite.mean(0), elite.std(0) + 1e-3
    return mu[0].cpu().numpy()


def run_window(env, ep: Episode, atype: int, t0: int, rng, policy="replay", model=None,
               scaler: ActionScaler | None = None, cem: CEMConfig | None = None):
    """Simulate one window ending at frame t0 (t0 >= W).

    Returns dict(frames (W,H,W,3) uint8, actions (W-1,10) raw env-action blocks
    a_{t0-W+1..t0-1}, states (W,7), type, t0, info).
    """
    u = _reset(env, ep, seed=int(ep.idx))
    first = t0 - W + 1  # first frame kept
    frames, states, blocks = {}, {}, {}
    ctx_z, ctx_a = [], []
    z_goal = None
    if policy == "cem":
        z_goal = encode(model, np.asarray(u._goal)[None], patch_layers=())["z"][0]
    k_cem = t0 - CEM_START
    for k in range(t0):
        if k >= first:  # frame k = state before executing block k
            frames[k] = u.render()
            states[k] = A.block_state(u)
            if policy == "cem":
                ctx_z.append(encode(model, frames[k][None], patch_layers=())["z"][0])
        if policy == "cem" and k >= k_cem:
            z_c = np.stack(ctx_z[-3:])
            a_c = np.stack(ctx_a[-(len(z_c) - 1):]) if len(z_c) > 1 else np.zeros((0, 10))
            blk = cem_plan(model, z_c, a_c, z_goal, cem or CEMConfig(), rng)
            raw = scaler.inverse(blk.reshape(FRAMESKIP, 2))
        else:
            raw = ep.action[k * FRAMESKIP : (k + 1) * FRAMESKIP]
        blocks[k] = np.asarray(raw)
        if policy == "cem" and k >= first:
            ctx_a.append(scaler.transform(np.asarray(raw)).reshape(10))
        for a_env in raw:
            env.step(np.asarray(a_env, dtype=np.float32))
    # anomalous (or clean) frame t0
    info = A.inject(u, atype, rng)
    img, info2 = A.finish_frame(u.render(), atype, rng)
    info.update(info2)
    frames[t0] = img
    states[t0] = A.block_state(u)
    ks = list(range(first, t0 + 1))
    return {
        "frames": np.stack([frames[k] for k in ks]),
        "actions": np.stack([blocks[k].reshape(10) for k in ks[:-1]]),
        "states": np.stack([states[k] for k in ks]),
        "type": atype,
        "t0": t0,
        "info": info,
    }


def process_windows(model, scaler: ActionScaler, wins: list[dict], patch_layers=(6, 12)):
    """Encode windows and compute LeWM residuals.

    Returns dict with z, patch{L} (N,W,192) and E (N,5,192): residuals e_{t-4..t}
    (e = z - z_hat, z_hat predicted from the 3 preceding frames and their actions).
    """
    N = len(wins)
    frames = np.concatenate([w["frames"] for w in wins])
    enc = encode(model, frames, patch_layers=patch_layers)
    out = {k: v.reshape(N, W, -1) for k, v in enc.items()}
    acts = np.stack([scaler.transform(w["actions"].reshape(W - 1, FRAMESKIP, 2)).reshape(W - 1, 10)
                     for w in wins])
    z = out["z"]
    E = np.zeros((N, N_RES, z.shape[-1]), dtype=np.float32)
    dev = model.device
    with torch.no_grad():
        for j in range(N_RES):
            end = W - N_RES + j  # predict frame `end` from frames end-3..end-1
            zt = torch.from_numpy(z[:, end - 3 : end]).float().to(dev)
            at = torch.from_numpy(acts[:, end - 3 : end]).float().to(dev)
            pred = model.predict(zt, model.action_encoder(at))[:, -1].cpu().numpy()
            E[:, j] = z[:, end] - pred
    out["E"] = E
    out["acts_norm"] = acts
    return out


def generate_dataset(model, scaler, data: ExpertData, ep_ids, per_ep_types, seed=0,
                     policy="replay", cem=None, progress=True):
    """For each episode: one clean window (ending t_c < t0) + one anomalous window (type
    given by ``per_ep_types``, ending t0). Returns a list of window dicts."""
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
            w = run_window(env, ep, typ, t, rng, policy=policy, model=model, scaler=scaler, cem=cem)
            w["episode"] = int(ei)
            w["policy"] = policy
            wins.append(w)
    env.close()
    return wins

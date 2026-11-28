"""Frozen LeWM loading, encoding and prediction residuals."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch
from einops import rearrange

IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

_KEY_MAP = [
    (r"encoder\.encoder\.layer\.(\d+)\.attention\.attention\.query\.", r"encoder.layers.\1.attention.q_proj."),
    (r"encoder\.encoder\.layer\.(\d+)\.attention\.attention\.key\.", r"encoder.layers.\1.attention.k_proj."),
    (r"encoder\.encoder\.layer\.(\d+)\.attention\.attention\.value\.", r"encoder.layers.\1.attention.v_proj."),
    (r"encoder\.encoder\.layer\.(\d+)\.attention\.output\.dense\.", r"encoder.layers.\1.attention.o_proj."),
    (r"encoder\.encoder\.layer\.(\d+)\.intermediate\.dense\.", r"encoder.layers.\1.mlp.fc1."),
    (r"encoder\.encoder\.layer\.(\d+)\.output\.dense\.", r"encoder.layers.\1.mlp.fc2."),
    (r"encoder\.encoder\.layer\.(\d+)\.", r"encoder.layers.\1."),
]


def remap_state_dict(sd: dict) -> dict:
    """Convert an old-transformers ViT key layout to the one installed here."""
    out = {}
    for k, v in sd.items():
        for pat, rep in _KEY_MAP:
            k2 = re.sub(pat, rep, k)
            if k2 != k:
                k = k2
                break
        out[k] = v
    return out


def load_lewm(name: str = "quentinll/lewm-pusht", device: str = "cuda"):
    """Load a pretrained LeWM, frozen and in eval mode (BatchNorm / dropout off)."""
    from hydra.utils import instantiate
    from stable_worldmodel.data import get_cache_dir
    from stable_worldmodel.wm.utils import _resolve

    cache = get_cache_dir(None, sub_folder="checkpoints")
    ckpt, config = _resolve(name, Path(cache))
    sd = torch.load(ckpt, map_location="cpu")
    model = instantiate(config)
    try:
        model.load_state_dict(sd)
    except RuntimeError:
        model.load_state_dict(remap_state_dict(sd))
    model = model.to(device).eval()
    model.requires_grad_(False)
    model.device = device
    return model


def preprocess(frames: np.ndarray, device="cuda", size: int = 224) -> torch.Tensor:
    """(T,H,W,3) uint8 -> (T,3,size,size) float, ImageNet-normalised."""
    x = torch.from_numpy(np.ascontiguousarray(frames)).to(device).permute(0, 3, 1, 2).float() / 255.0
    if x.shape[-1] != size:
        x = torch.nn.functional.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    return (x - IMNET_MEAN.to(device)) / IMNET_STD.to(device)


@torch.no_grad()
def encode(model, frames: np.ndarray, patch_layers=(6, 12), batch: int = 64):
    """Encode frames (T,H,W,3) uint8.

    Returns dict: z (T,192) projected CLS latent (what the predictor sees), and
    ``patch{L}`` (T,192): mean-pooled patch tokens (CLS excluded) of encoder layer L
    (GEOPHYS-style features).
    """
    zs, pooled = [], {l: [] for l in patch_layers}
    for i in range(0, len(frames), batch):
        x = preprocess(frames[i : i + batch], model.device)
        out = model.encoder(x, interpolate_pos_encoding=True, output_hidden_states=True)
        zs.append(model.projector(out.last_hidden_state[:, 0]))
        for l in patch_layers:
            pooled[l].append(out.hidden_states[l][:, 1:].mean(1))
    res = {"z": torch.cat(zs).cpu().numpy()}
    for l in patch_layers:
        res[f"patch{l}"] = torch.cat(pooled[l]).cpu().numpy()
    return res


@torch.no_grad()
def predict_next(model, z: np.ndarray, act: np.ndarray) -> np.ndarray:
    """One-step prediction.

    z: (n,192) context latents (n<=3); act: (n,10) the (normalised) 10-D actions
    taken from each context frame. Returns z_hat for the frame following the context.
    """
    zt = torch.from_numpy(z).float().to(model.device)[None]
    at = torch.from_numpy(act).float().to(model.device)[None]
    pred = model.predict(zt, model.action_encoder(at))
    return pred[0, -1].cpu().numpy()


def window_residual(model, z: np.ndarray, act: np.ndarray, history: int = 3) -> np.ndarray:
    """Residual e_t = z_t - z_hat_t for the LAST frame of a window.

    z: (W,192) latents z_{t-W+1..t}; act: (W,10) actions where act[i] is the action
    executed between frame i and i+1 (the last row is unused). Context = the
    ``history`` frames before t.
    """
    ctx = slice(len(z) - 1 - history, len(z) - 1)
    zh = predict_next(model, z[ctx], act[ctx])
    return z[-1] - zh


@torch.no_grad()
def episode_residuals(model, z: np.ndarray, act10: np.ndarray, history: int = 3) -> np.ndarray:
    """Teacher-forced one-step residuals along a whole episode.

    z: (T,192); act10: (>=T-1,10) normalised blocks (act10[i] between frame i and i+1).
    Returns e (T-history,192) for t = history..T-1 (z_t - z_hat_t).
    """
    T = len(z)
    idx = np.arange(history, T)
    ctx = idx[:, None] - history + np.arange(history)[None]
    zt = torch.from_numpy(z[ctx]).float().to(model.device)
    at = torch.from_numpy(act10[ctx]).float().to(model.device)
    pred = model.predict(zt, model.action_encoder(at))[:, -1].cpu().numpy()
    return z[idx] - pred


@torch.no_grad()
def imagine(model, z: np.ndarray, act10: np.ndarray, start: int = 0, horizon: int = 10, history: int = 3):
    """Autoregressive rollout from z[start:start+history] with the true actions.

    Returns (z_hat (h,192), z_true (h,192)) for frames start+history .. start+history+h-1.
    """
    ctx = list(torch.from_numpy(z[start : start + history]).float().to(model.device))
    acts = torch.from_numpy(act10).float().to(model.device)
    preds = []
    h = min(horizon, len(z) - start - history)
    for j in range(h):
        zc = torch.stack(ctx[-history:])[None]
        ac = acts[start + j : start + j + history][None]
        nxt = model.predict(zc, model.action_encoder(ac))[0, -1]
        preds.append(nxt)
        ctx.append(nxt)
    zh = torch.stack(preds).cpu().numpy()
    return zh, z[start + history : start + history + h]

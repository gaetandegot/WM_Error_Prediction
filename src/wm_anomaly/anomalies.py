"""Anomaly injectors for PushT.

Class ids (A_t): 0 clean, 1 teleport, 2 colour change, 3 random rotation, 4 occluder.

Simulator-state anomalies (teleport, rotation, colour) mutate the unwrapped env right
before the anomalous frame is rendered. The occluder is a render-time patch applied to
the rendered frame. Every injector returns a small dict describing what was done.
"""
from __future__ import annotations

import numpy as np

CLEAN, TELEPORT, COLOUR, ROTATION, OCCLUDER = 0, 1, 2, 3, 4
NAMES = {0: "clean", 1: "teleport", 2: "colour", 3: "rotation", 4: "occluder"}

# Colours never seen by LeWM in training (block is LightSlateGray, agent RoyalBlue, bg white).
UNSEEN_COLOURS = np.array(
    [[220, 20, 20], [20, 180, 40], [250, 140, 0], [160, 30, 200], [0, 0, 0], [240, 220, 0]],
    dtype=np.uint8,
)


def block_state(env) -> np.ndarray:
    """[agent_x, agent_y, block_x, block_y, block_angle, vx, vy] from the unwrapped env."""
    return np.asarray(env._get_obs(), dtype=np.float64)


def teleport_block(env, rng, min_dist=120.0):
    """Move the T block to a random far-away spot (agent untouched); physics continues."""
    s = block_state(env)
    agent, old = s[:2], s[2:4]
    for _ in range(200):
        new = rng.uniform(100, 400, size=2)
        if np.linalg.norm(new - old) >= min_dist and np.linalg.norm(new - agent) >= 80:
            break
    env.block.position = tuple(new)
    env.block.velocity = (0.0, 0.0)
    env.block.angular_velocity = 0.0
    env.space.step(env.dt)
    return {"type": TELEPORT, "from": old.tolist(), "to": new.tolist()}


def rotate_block(env, rng, min_delta=np.pi / 2):
    """Set the block to a random new orientation (at least ``min_delta`` away)."""
    s = block_state(env)
    delta = rng.uniform(min_delta, 2 * np.pi - min_delta)
    env.block.angle = float(s[4] + delta)
    env.block.angular_velocity = 0.0
    env.space.step(env.dt)
    return {"type": ROTATION, "delta": float(delta)}


def change_colour(env, rng):
    """Recolour the block with an unseen colour; takes effect at the next render."""
    col = UNSEEN_COLOURS[rng.integers(len(UNSEEN_COLOURS))]
    env.variation_space.set_value({"block.color": col})
    return {"type": COLOUR, "rgb": col.tolist()}


def occlude(frame: np.ndarray, rng, size_frac=(0.25, 0.4), rgb=(90, 90, 90)):
    """Paste a grey square at a random location of a rendered (H,W,3) frame."""
    h, w = frame.shape[:2]
    sz = int(rng.uniform(*size_frac) * h)
    y0 = int(rng.integers(0, h - sz))
    x0 = int(rng.integers(0, w - sz))
    out = frame.copy()
    out[y0 : y0 + sz, x0 : x0 + sz] = np.array(rgb, dtype=out.dtype)
    return out, {"type": OCCLUDER, "box": [x0, y0, sz]}


def inject(env, atype: int, rng):
    """Apply a state-level anomaly (types 1-3). Occluder (4) is handled on the frame.

    Returns the info dict (empty for clean / occluder).
    """
    if atype == TELEPORT:
        return teleport_block(env, rng)
    if atype == ROTATION:
        return rotate_block(env, rng)
    if atype == COLOUR:
        return change_colour(env, rng)
    return {}


def finish_frame(frame: np.ndarray, atype: int, rng):
    """Post-process the rendered frame (only the occluder acts here)."""
    if atype == OCCLUDER:
        return occlude(frame, rng)
    return frame, {}

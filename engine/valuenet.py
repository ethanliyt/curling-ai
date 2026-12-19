"""Learned position evaluation (M5): features and a numpy forward pass.

A small DeepSets network per shot index s predicts the distribution of the current end's
result for the HAMMER team (k = -8..8), given
  - the stones (position, team, house / guard / centre-line flags),
  - shot number and stones left,
  - both teams' skill indices and the ice,
  - the game situation as an end-value vector u[k] = hammer team's win probability if the end
    finishes with result k (so must-steal ends, blank-or-one ends, ... are all just inputs).
Weights are trained with PyTorch (tools/m5_train.py) and stored as .npz; inference here is
plain numpy so the game engine never needs PyTorch.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from . import constants as C

DEFAULT_MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


def models_key(directory: str | None = None) -> tuple:
    """(directory, newest .npz mtime) for a models folder (default: models/), or (None, 0.0) when
    it holds no models. The key changes when models are replaced, so everything cached on it
    (worker nets, win-probability tables) is rebuilt without restarting the engine."""
    d = directory or DEFAULT_MODELS
    if not os.path.isdir(d):
        return (None, 0.0)
    files = [os.path.join(d, f) for f in os.listdir(d) if f.endswith(".npz")]
    return (d, max((os.path.getmtime(f) for f in files), default=0.0)) if files else (None, 0.0)


N_STONE_F = 8
N_GLOBAL_F = 13
N_U = 17
N_OUT = 17
Z2 = C.ROCK_Z * C.ROCK_Z


def stone_features(pos: np.ndarray, alive: np.ndarray, hammer: np.ndarray) -> np.ndarray:
    """pos (B,16,2), alive (B,16), hammer (B,) -> (B,16,8) float32."""
    x = pos[..., 0]
    y = pos[..., 1]
    d = np.sqrt(x * x + y * y + Z2)
    team = (np.arange(16) // 8)[None, :]
    is_h = (team == hammer[:, None]).astype(np.float32)
    in_house = d < C.HOUSE_EDGE
    guard = (y <= 93.0) & (np.abs(x) < 6.54) & (y > 0.46) & ~in_house
    centre = np.abs(x) <= C.CENTRE_LINE_TOUCH
    f = np.stack([x / 6.0, np.clip(y, -7.0, 25.0) / 12.0, is_h, np.minimum(d, 30.0) / 6.0,
                  guard, centre & guard, in_house, y < 0.0], axis=-1).astype(np.float32)
    return f * alive[..., None]


def global_features(shot: np.ndarray, skills: np.ndarray, ice: np.ndarray) -> np.ndarray:
    """shot (B,), skills (B,6) = hammer team (line, weight, sweep) + other team, ice (B,4) indices."""
    thrown_h = shot // 2
    thrown_n = (shot + 1) // 2
    g = np.column_stack([
        shot / 15.0, (8 - thrown_h) / 8.0, (8 - thrown_n) / 8.0,
        skills / 8.0,
        ice[:, 0] / 28.0, ice[:, 1] / 50.0, ice[:, 2] / 60.0, ice[:, 3],
    ]).astype(np.float32)
    return g


class ValueNet:
    """numpy inference for one shot index."""

    def __init__(self, path: Path):
        w = np.load(path)
        self.p = {k: w[k].astype(np.float32) for k in w.files}

    def predict(self, sf: np.ndarray, mask: np.ndarray, gf: np.ndarray, u: np.ndarray) -> np.ndarray:
        p = self.p
        h = np.maximum(sf @ p["phi1.w"] + p["phi1.b"], 0.0)
        h = np.maximum(h @ p["phi2.w"] + p["phi2.b"], 0.0)
        h = h * mask[..., None]
        s = h.sum(axis=1)
        cnt = np.maximum(mask.sum(axis=1, keepdims=True), 1.0)
        z = np.concatenate([s / 8.0, s / cnt, gf, u], axis=1)
        z = np.maximum(z @ p["rho1.w"] + p["rho1.b"], 0.0)
        z = np.maximum(z @ p["rho2.w"] + p["rho2.b"], 0.0)
        logits = z @ p["out.w"] + p["out.b"]
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True)


class ModelSet:
    """Models for each shot index found in a directory (v00.npz ... v15.npz)."""

    def __init__(self, directory: Path | None):
        self.nets: dict[int, ValueNet] = {}
        if directory is not None and Path(directory).is_dir():
            for s in range(16):
                f = Path(directory) / f"v{s:02d}.npz"
                if f.exists():
                    self.nets[s] = ValueNet(f)

    def has(self, shot: int) -> bool:
        return shot in self.nets

    def end_distribution(self, shot: int, pos: np.ndarray, alive: np.ndarray, hammer: int,
                         skills_h: tuple, skills_n: tuple, ice: tuple, u_h: np.ndarray) -> np.ndarray:
        """Batch of positions (B,16,2)/(B,16) at the same shot -> (B,17) P(hammer team result k).
        u_h is one end-value vector (17,) for the whole batch, or one per position (B,17)."""
        b = pos.shape[0]
        hm = np.full(b, hammer)
        sf = stone_features(pos, alive, hm)
        mask = alive.astype(np.float32)
        sk = np.tile(np.array(list(skills_h) + list(skills_n), dtype=np.float32), (b, 1))
        gf = global_features(np.full(b, shot), sk, np.tile(np.array(ice, dtype=np.float32), (b, 1)))
        u = np.asarray(u_h, dtype=np.float32)
        uu = u if u.ndim == 2 else np.tile(u, (b, 1))
        return self.nets[shot].predict(sf, mask, gf, uu)

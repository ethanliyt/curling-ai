"""The game's execution-error model (SPEC §5), vectorised.

Thrown inputs are a deterministic function of the call, the team's skill indices and two
standard normals (z_line, z_weight), exactly as in GameController.CalculateLine/WeightWithError
(Randomness.Gaussian divides 2σ by 1.5 and shifts the mean by 0.5·tol·2σ).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm, qmc

from . import constants as C

DF = np.array(C.DF, dtype=float)


@dataclass(frozen=True)
class Skill:
    """A team's skill dropdown indices (0 = perfect ... 8 = worst)."""
    line: int = 4
    weight: int = 4
    sweep: int = 4

    @property
    def line_2s(self) -> float:
        return C.LINE_2SIGMA[self.line]

    @property
    def draw_2s(self) -> float:
        return C.DRAW_WEIGHT_2SIGMA[self.weight]

    @property
    def takeout_2s(self) -> float:
        return C.TAKEOUT_WEIGHT_2SIGMA[self.weight]

    @property
    def sweeper_strength(self) -> float:
        return C.SWEEPER_STRENGTH_FT[self.sweep]

    @staticmethod
    def from_state(skills_row) -> "Skill":
        # bridge state: [overall, line, weight, sweep]
        return Skill(int(skills_row[1]), int(skills_row[2]), int(skills_row[3]))


def interp_df(idx_float: np.ndarray) -> np.ndarray:
    """GameController.Interpolate_Df with clamping to [0, 40]."""
    x = np.clip(idx_float, 0.0, 40.0)
    lo = np.floor(x).astype(int)
    hi = np.ceil(x).astype(int)
    frac = np.where(hi != lo, (x - lo) / np.maximum(hi - lo, 1), 0.0)
    return DF[lo] + frac * (DF[hi] - DF[lo])


def weight_shift(weight_tol: int) -> float:
    return {0: -0.5, 1: 0.0, 2: 0.5}[int(weight_tol)]


def thrown_distance(weight: int, weight_tol: int, skill: Skill, z: np.ndarray) -> np.ndarray:
    """Distance actually thrown for standard normals z (vector)."""
    g = np.asarray(z, dtype=float) / 1.5
    h = weight_shift(weight_tol)
    ideal = DF[weight]
    a = ideal + skill.draw_2s * (g + h)
    b = interp_df(weight + skill.takeout_2s / 0.5 * (g + h))
    return np.where(np.abs(a - ideal) > np.abs(b - ideal), a, b)


def thrown_broom(broom_x: float, line_tol: int, skill: Skill, z: np.ndarray) -> np.ndarray:
    s2 = skill.line_2s
    return broom_x + np.asarray(z, dtype=float) * (s2 / 1.5) + 0.5 * int(line_tol) * s2


def sweeper_call_distance(weight: int, weight_tol: int, skill: Skill, z: np.ndarray) -> np.ndarray:
    """Noisy called distance behind the sweepers' estimate (uses the called weight + tolerance)."""
    return thrown_distance(weight, weight_tol, skill, z)


class NormalSampler:
    """Scrambled-Sobol standard normals shared across candidates (common random numbers)."""

    def __init__(self, dims: int = 6, seed: int = 0):
        self.dims = dims
        self.seed = seed
        self._cache: dict[int, np.ndarray] = {}

    def get(self, n: int) -> np.ndarray:
        if n not in self._cache:
            m = int(np.ceil(np.log2(max(n, 2))))
            s = qmc.Sobol(d=self.dims, scramble=True, seed=self.seed).random_base2(m)[:n]
            self._cache[n] = norm.ppf(np.clip(s, 1e-6, 1 - 1e-6))
        return self._cache[n]

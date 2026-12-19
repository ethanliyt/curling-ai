"""Win probability by (ends completed, score difference, hammer) under Chess On Ice's rules.

Rules (SPEC §6): 8 regulation ends; if tied after 8, one extra end; after it the game ends even
if tied (a tie is worth 0.5). Scorer loses the hammer; a blank or steal leaves it in place.

The per-end score distribution for the hammer team depends on both teams' skill and on the game
situation. `NetWinProb` (used whenever models/ has the start-of-end model v00) takes it from the
trained models for the two teams as they are; `WinProb` is the old hand-set fallback that
interpolates between elite and club distributions by the teams' average skill.
The in-end search uses `end_value_vector`: what each possible end result is worth to a team,
so every game situation (must-steal, keep-it-clean, ...) is just a different vector.
"""
from __future__ import annotations

import numpy as np

N_ENDS = 8
MAX_ENDS = 9          # one extra end
KMAX = 8              # end results -8..8 for the hammer team (negative = steal)

_ELITE = {1: .30, 2: .27, 3: .08, 4: .02, 0: .16, -1: .13, -2: .035, -3: .005}
_CLUB = {1: .26, 2: .22, 3: .12, 4: .05, 5: .02, 0: .08, -1: .15, -2: .07, -3: .03}


def end_distribution(skill_mean: float) -> np.ndarray:
    """P(hammer team scores k), k = -8..8, for an average skill dropdown index (0..8)."""
    s = float(np.clip((skill_mean - 2.0) / 4.0, 0.0, 1.0))
    p = np.zeros(2 * KMAX + 1)
    for k in range(-KMAX, KMAX + 1):
        p[k + KMAX] = (1 - s) * _ELITE.get(k, 0.0) + s * _CLUB.get(k, 0.0)
    return p / p.sum()


class WinProb:
    """WP for team 0 ("A") given ends completed e, diff d = A - B, hammer h (0 or 1)."""

    def __init__(self, dist: np.ndarray | None = None, skill_mean: float = 4.0):
        self.dist = end_distribution(skill_mean) if dist is None else np.asarray(dist, float)
        self._cache: dict[tuple[int, int, int], float] = {}

    def wp(self, e: int, d: int, h: int) -> float:
        """Probability that team 0 wins (ties = 0.5) from the start of end e+1."""
        key = (e, d, h)
        if key in self._cache:
            return self._cache[key]
        if e >= N_ENDS and (d != 0 or e >= MAX_ENDS):
            v = 1.0 if d > 0 else 0.0 if d < 0 else 0.5
        else:
            v = 0.0
            for k in range(-KMAX, KMAX + 1):
                pk = self.dist[k + KMAX]
                if pk == 0.0:
                    continue
                # k is the hammer team's result; convert to team-0 diff change
                dd = k if h == 0 else -k
                if k > 0:
                    nh = 1 - h          # hammer team scored -> loses hammer
                else:
                    nh = h              # blank or steal -> hammer stays
                v += pk * self.wp(e + 1, max(-20, min(20, d + dd)), nh)
        self._cache[key] = v
        return v

    def team_wp(self, team: int, e: int, d_team: int, hammer_team: int) -> float:
        """WP for `team` with diff d_team = team - opponent."""
        d0 = d_team if team == 0 else -d_team
        w0 = self.wp(e, d0, hammer_team)
        return w0 if team == 0 else 1.0 - w0

    def end_value_vector(self, team: int, ends_done: int, d_team: int, hammer_team: int) -> np.ndarray:
        """u[k + 8] = WP for `team` if the current end finishes with result k for `team`."""
        u = np.zeros(2 * KMAX + 1)
        for k in range(-KMAX, KMAX + 1):
            if k > 0:
                nh = 1 - team          # team scored -> opponent gets hammer
            elif k < 0:
                nh = team              # opponent scored -> team gets hammer
            else:
                nh = hammer_team       # blank
            u[k + KMAX] = self.team_wp(team, ends_done + 1, max(-20, min(20, d_team + k)), nh)
        return u


DMAX = 20             # score differences beyond +-20 are treated as +-20 (the game is decided)


class NetWinProb(WinProb):
    """WP from the trained start-of-end model (models/v00) for these two teams on this ice.

    Backward induction over the ends: what each result of end e is worth comes from the table for
    the later ends; the model gives that end's result distribution when both teams throw the AI's
    best calls for exactly that situation; WP at the start of end e = sum over k of P(k) x value(k).
    So, unlike the hand-set table:
      - each team keeps its own skill (the old table averaged the two);
      - the odds follow the game at these skills (at club level far more steals and fewer blanks);
      - they follow the score too: a team that leads late keeps it clean, one that trails takes
        risks, exactly as the in-end search plays it.
    """

    def __init__(self, models, skills: tuple, ice_idx: tuple):
        self.skills = tuple(skills)
        self.ice_idx = tuple(ice_idx)
        ks = np.arange(-KMAX, KMAX + 1)
        ds = np.arange(-DMAX, DMAX + 1)
        nd = ds.size
        final = np.where(ds > 0, 1.0, np.where(ds < 0, 0.0, 0.5))
        W = np.empty((MAX_ENDS + 1, nd, 2))          # team 0's WP: [ends done, diff + DMAX, hammer]
        W[MAX_ENDS] = final[:, None]                  # after the extra end the game is over
        P = np.zeros((MAX_ENDS, nd, 2, ks.size))      # P(hammer team's end result = k)
        pos = np.zeros((nd, 16, 2))
        alive = np.zeros((nd, 16), dtype=bool)        # an empty sheet: the start of an end
        for e in range(MAX_ENDS - 1, -1, -1):
            for h in (0, 1):
                dn = ds[:, None] + (ks if h == 0 else -ks)[None, :]      # team 0's diff after the end
                nh = np.broadcast_to(np.where(ks > 0, 1 - h, h), (nd, ks.size))   # scorer loses the hammer
                w0 = W[e + 1, np.clip(dn, -DMAX, DMAX) + DMAX, nh]
                u_h = w0 if h == 0 else 1.0 - w0                          # the hammer team's view
                sh, sn = self.skills[h], self.skills[1 - h]
                p = models.end_distribution(0, pos, alive, h, (sh.line, sh.weight, sh.sweep),
                                            (sn.line, sn.weight, sn.sweep), self.ice_idx, u_h)
                p = np.asarray(p, float)
                p /= p.sum(axis=1, keepdims=True)
                P[e, :, h] = p
                wh = (p * u_h).sum(axis=1)
                W[e, :, h] = wh if h == 0 else 1.0 - wh
            if e >= N_ENDS:                           # after 8 ends only a tie plays on
                W[e, ds != 0] = final[ds != 0, None]
        self.W = W
        self.start_dist = P
        self.dist = P[0, DMAX, 0]                     # first end, tied (for reference)
        self._cache = {}

    def wp(self, e: int, d: int, h: int) -> float:
        if e >= MAX_ENDS or (e >= N_ENDS and d != 0):
            return 1.0 if d > 0 else 0.0 if d < 0 else 0.5
        return float(self.W[e, max(-DMAX, min(DMAX, d)) + DMAX, h])

    def end_odds(self, e: int, d: int, h: int) -> np.ndarray:
        """P(hammer team's result = k), k = -8..8, at the start of end e+1 (team 0's diff d)."""
        return self.start_dist[min(e, MAX_ENDS - 1), max(-DMAX, min(DMAX, d)) + DMAX, h]


_TABLES: dict = {}
_START_NETS: dict = {}


def win_table(models_key: tuple, skills: tuple, ice) -> WinProb:
    """The game's win-probability table for these two teams and this ice: from the trained
    start-of-end model when the models folder has one, else the hand-set table. Cached per models
    version (models_key from valuenet.models_key), skills and ice."""
    sk = tuple((int(s.line), int(s.weight), int(s.sweep)) for s in skills)
    ice_idx = (int(ice.curl_idx), int(ice.hoghog_idx), int(ice.split_idx), int(ice.split_type))
    key = (tuple(models_key or (None, 0.0)), sk, ice_idx)
    t = _TABLES.get(key)
    if t is not None:
        return t
    models = _start_model(key[0])
    if models is None:
        a, b = skills
        t = WinProb(skill_mean=(a.line + a.weight + b.line + b.weight) / 4.0)
    else:
        t = NetWinProb(models, skills, ice_idx)
    if len(_TABLES) >= 64:
        _TABLES.clear()
    _TABLES[key] = t
    return t


def _start_model(models_key: tuple):
    """A ModelSet holding just the start-of-end model (v00), or None if there isn't one."""
    if models_key not in _START_NETS:
        from pathlib import Path

        from .valuenet import ModelSet, ValueNet
        d = models_key[0]
        f = Path(d) / "v00.npz" if d else None
        ms = None
        if f is not None and f.exists():
            ms = ModelSet(None)
            ms.nets[0] = ValueNet(f)
        _START_NETS.clear()
        _START_NETS[models_key] = ms
    return _START_NETS[models_key]

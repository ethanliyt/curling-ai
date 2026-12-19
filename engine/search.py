"""Noise-aware shot selection (engine v1).

For each candidate call: sample the thrower's execution error (the game's model, shared quasi-
random samples across candidates), simulate with the exact replica, apply the rules, then play
the rest of the end with a fast curling rollout policy (both teams at their own skill) and score
it. Each end result is converted to win probability with the game-situation value vector, so
the same code calls "force them to one" or "keep it clean" depending on score, end and hammer.
Successive halving spends the time budget on the most promising calls.
"""
from __future__ import annotations

import dataclasses
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from . import constants as C
from .noise import NormalSampler, Skill, sweeper_call_distance, thrown_broom, thrown_distance
from .paths import PathTable
from .physics import SWEEP_NONE, SWEEP_WEIGHT, Ice, Position, make_params, throw
from .rules import (apply_r6, delivered_index, in_house, is_guard, pin_distance, r7_restore,
                    r7_violation, signed_score, thrower)
from .shots import Call, W_NORMAL, draw_call, generate, stone_label
from .valuenet import DEFAULT_MODELS, models_key
from .wp import KMAX, WinProb, win_table

N_SWEEP_DRAWS = 6
KS = np.arange(-KMAX, KMAX + 1)

# Miss side: the finalists are also tried with the other 8 line / weight tolerance settings
# (which way a miss goes: light / heavy, wide / narrow), screened on the shared 48 throws. The best
# one replaces the call's default only if it wins again on MISS_CONFIRM_N fresh throws, by more than
# MISS_MARGIN and by MISS_Z standard errors of that paired difference (picking the best of 8 on the
# same throws flatters it; and the noise of a difference runs from ~0.1 point early in an end to
# ~1.5 points on the last stones, so a fixed margin would let noise through late).
MISS_SCREEN_N = 48
MISS_CONFIRM_N = 128
MISS_MARGIN = 0.001
MISS_Z = 2.0


def miss_gain_confirmed(v_base: np.ndarray, v_var: np.ndarray) -> float | None:
    """The variant's gain over the base on the same throws, if it clears MISS_MARGIN and MISS_Z
    standard errors; else None."""
    d = np.asarray(v_var) - np.asarray(v_base)
    gain = float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else 0.0
    return gain if gain > MISS_MARGIN and gain > MISS_Z * se else None


# Near-ties: calls within NEAR_TIE win chance of the best are level (the search's own noise is
# about that size); a level call NEAR_TIE_MAKE easier to make can be put first (near_tie_pick).
# Off by default since 2026-12-13: rescored on new throws, the easier call was worth 0.15 points
# less each time it was picked, 2.3% win chance a game (docs/REFINEMENTS.md). The coach still says
# when a level call is easier to make.
NEAR_TIE = 0.005
NEAR_TIE_MAKE = 0.10
# Reply lookahead: for the finalists, LOOKAHEAD_N of the 128 throws also get a search of the
# opponent's best reply, and the value moves by the average reply correction. Stone 15 only since
# 2026-12-13: it didn't pick better calls on stones 13-15 (docs/REFINEMENTS.md), but on stone 15,
# where the reply is the exactly scored last stone, it keeps the win chance shown honest (the
# one-shot value ran 1.7 points high there); on stones 13-14 it only cost time and power.
LOOKAHEAD_SHOTS = (14,)
LOOKAHEAD_N = 12
REPLY_STAGES = ((None, 2), (24, 8), (6, 32))


def lookahead_stones(shots: tuple = LOOKAHEAD_SHOTS) -> str:
    """Where the reply lookahead acts, for the coach's text: 'stone 15' or 'stones 13–15'."""
    s = sorted(k + 1 for k in shots)
    if not s:
        return ""
    return f"stone {s[0]}" if len(s) == 1 else f"stones {s[0]}–{s[-1]}"


@dataclass
class Situation:
    pos: np.ndarray
    alive: np.ndarray
    shot: int                    # index of the stone about to be thrown (0..15)
    hammer: int
    end: int                     # ends completed before this one (0-based end index)
    score: tuple                 # totals (team0, team1)
    skills: tuple                # (Skill team0, Skill team1)
    ice: Ice
    coll: dict = field(default_factory=dict)

    @property
    def team(self) -> int:
        return thrower(self.shot, self.hammer)

    def params(self) -> np.ndarray:
        return make_params(self.ice, (self.skills[0].sweeper_strength, self.skills[1].sweeper_strength), self.coll)

    def skill_mean(self) -> float:
        a, b = self.skills
        return (a.line + a.weight + b.line + b.weight) / 4.0

    @staticmethod
    def from_state(st: dict, coll: dict | None = None) -> "Situation":
        p = Position.from_state(st)
        return Situation(p.pos, p.alive, int(st["shot"]), int(st["hammer"]), int(st["end"]),
                         tuple(st["totals"]), (Skill.from_state(st["skills"][0]), Skill.from_state(st["skills"][1])),
                         Ice.from_state(st["ice"]), coll or {})


# ---------------------------------------------------------------- worker-side state

_W: dict = {}


def _worker_ctx(ice: Ice, params_key: tuple, params: np.ndarray):
    key = (ice.curl_idx, ice.hoghog_idx, ice.split_idx, ice.split_type, params_key)
    if _W.get("key") != key:
        _W["key"] = key
        _W["pt"] = PathTable(params, stride=4)
        _W["params"] = params
    return _W["pt"], _W["params"]


def execute(pt: PathTable, params: np.ndarray, pos, alive, shot, hammer, call: Call, skill: Skill,
            z: np.ndarray):
    """Throw `call` with normals z = (z_line, z_weight, z_sweep...). Returns (pos, alive, r7)."""
    team = thrower(shot, hammer)
    bx = float(thrown_broom(call.broom_x, call.line_tol, skill, z[0]))
    dist = float(thrown_distance(call.weight, call.weight_tol, skill, z[1]))
    if call.sweep_mode == SWEEP_WEIGHT:
        calls_d = sweeper_call_distance(call.weight, call.weight_tol, skill, z[2:2 + N_SWEEP_DRAWS])
    else:
        calls_d = np.array([dist])
    shooter = delivered_index(shot, hammer)
    before = Position()
    before.pos[:] = pos
    before.alive[:] = alive
    before.alive[shooter] = False
    out, _, _ = throw(before, shooter, bx, dist, call.cw, params, call.sweep_mode,
                      call.sweep_target_y, 0.25, np.asarray(calls_d, float))
    npos, nalive, _ = apply_r6(before.pos, before.alive, out.pos, out.alive, shot, hammer)
    r7 = False
    if r7_violation(before.pos, before.alive, npos, nalive, shot, hammer):
        r7 = True
        npos, nalive = r7_restore(before.pos, before.alive, shot, hammer)   # victim's usual choice
    return npos, nalive, r7


# ---------------------------------------------------------------- rollout policy

def _house(pos, alive):
    hs = [(pin_distance(pos[i, 0], pos[i, 1]), i) for i in range(16)
          if alive[i] and in_house(pos[i, 0], pos[i, 1])]
    hs.sort()
    return hs


_RING = [(0.0, 0.0)] + [(r * math.sin(a), r * math.cos(a))
                         for r in (0.9, 1.8, 2.7, 3.6) for a in np.radians([0, 50, -50, 110, -110, 180])]


def policy(pt: PathTable, pos, alive, shot, hammer) -> Call:
    """A fast, reasonable curling policy used only inside rollouts (both teams, all skills)."""
    team = thrower(shot, hammer)
    opp = 1 - team
    hs = _house(pos, alive)
    owner = hs[0][1] // 8 if hs else -1
    last = shot == 15

    def try_draw(targets, limit=8):
        n = 0
        for tgt in targets:
            for cw in (tgt[0] < 0.0, tgt[0] >= 0.0):   # curl toward the centre first
                c = draw_call(pt, tgt, cw, "draw", "", pos, alive)
                if c is not None:
                    return c
            n += 1
            if n >= limit:
                break
        return None

    def try_hit(i):
        rho = float(np.hypot(pos[i, 0], pos[i, 1] - 126.0))
        for off in (0.0, 0.3, -0.3):
            for cw in (pos[i, 0] >= 0.0, pos[i, 0] < 0.0):
                bx = pt.broom_for_hit(W_NORMAL, cw, pos[i], off)
                if bx is None or abs(bx) > 7.0:
                    continue
                if pt.first_blocker(W_NORMAL, cw, bx, pos, alive, ignore=(i,), until_rho=rho - 0.5) < 0:
                    return Call("hit", "", bx, W_NORMAL, cw, 0, 1, SWEEP_NONE, 0.0, tuple(pos[i]), i)
        return None

    def beat(d_best):
        """Open draw targets closer to the pin than d_best (closest first)."""
        return [t for t in _RING if math.hypot(*t) < d_best - 0.35]

    if shot < 5 and not hs:
        if team != hammer:
            has_cg = any(alive[i] and is_guard(pos[i, 0], pos[i, 1]) and abs(pos[i, 0]) < 1.2
                         for i in range(team * 8, team * 8 + 8))
            c = try_draw([(0.0, 3.0), (0.8, 2.0), (-0.8, 2.0)] if has_cg else [(0.0, 13.0)])
        else:
            c = try_draw([(2.0, 1.5), (-2.0, 1.5), (3.0, 12.0)])
        if c is not None:
            return c
    if owner == opp:
        # count how many opponent stones are scoring; the shot rock first
        mine = [d for d, i in hs if i // 8 == team]
        my_best = mine[0] if mine else 99.0
        counting = [i for d, i in hs if i // 8 == opp and d < my_best]
        c = try_hit(counting[0])
        if c is None:
            c = try_draw(beat(hs[0][0]))
        if c is None:
            for i in counting[1:]:
                c = try_hit(i)
                if c is not None:
                    break
        if c is not None:
            return c
    elif owner == team:
        if last:
            # last stone with shot rock: draw for another point if open, else keep it clean
            theirs = [d for d, i in hs if i // 8 == opp]
            c = try_draw(beat(theirs[0] if theirs else 6.0), limit=5)
            return c if c is not None else Call("throwaway", "", 6.6, 34, True, 0, 1)
        if shot >= 9:
            s = hs[0][1]
            gx, gy = pos[s, 0], pos[s, 1] + 7.0
            if gy < 20.0:
                c = try_draw([(gx, gy)])
                if c is not None:
                    return c
    c = try_draw(_RING)
    if c is not None:
        return c
    return Call("throwaway", "", 6.6, 34, True, 0, 1)


def rollout(pt, params, pos, alive, shot, hammer, skills, rng) -> int:
    """Play out the rest of the end from `shot`; returns the end score signed for team 0."""
    pos = pos.copy()
    alive = alive.copy()
    for s in range(shot, 16):
        call = policy(pt, pos, alive, s, hammer)
        z = rng.standard_normal(2 + N_SWEEP_DRAWS)
        pos, alive, _ = execute(pt, params, pos, alive, s, hammer, call, skills[thrower(s, hammer)], z)
    return signed_score(pos, alive, 0)


# ---------------------------------------------------------------- evaluation task

def _worker_models(models_key):
    """models_key = (directory or None, newest model mtime): reload when models are added."""
    if "models" not in _W or _W.get("models_key") != models_key:
        from .valuenet import ModelSet
        _W["models_key"] = models_key
        _W["models"] = ModelSet(models_key[0] if models_key else None)
    return _W["models"]


def _moved(pos, alive, npos, nalive, i) -> bool:
    if not alive[i]:
        return False
    if not nalive[i]:
        return True
    return (npos[i, 0] - pos[i, 0]) ** 2 + (npos[i, 1] - pos[i, 1]) ** 2 > 0.0025   # > 0.05 ft


def _rho(x, y) -> float:
    """Distance from the hack (0, 126): how far along the sheet a point is for the thrower."""
    return math.hypot(x, y - 126.0)


def contacts(call: Call, pos, alive, npos, nalive, shooter: int) -> tuple[bool, bool]:
    """(obstacle, backing) for one simulated throw.

    Obstacle: a stone in FRONT of the target (closer to the thrower by more than a stone width)
    was moved, i.e. the throw ran into something on the way. Backing: a stone level with or
    BEHIND the target was moved, e.g. a heavy draw stopped by the stone behind it.
    For hits, contacts only count when the target itself was missed (it didn't move)."""
    t = call.target_stone
    hit_kind = call.kind in ("hit", "peel", "tap", "raise", "double", "triple", "runback", "split", "tick") \
        and t >= 0
    if hit_kind and _moved(pos, alive, npos, nalive, t):
        return False, False
    if t >= 0:
        rt = _rho(pos[t, 0], pos[t, 1])
    elif call.target:
        rt = _rho(call.target[0], call.target[1])
    else:
        rt = 1e9                        # throw-away: anything touched is in the way
    skip = (shooter, t) if (call.kind == "freeze" or hit_kind) else (shooter,)
    obstacle = backing = False
    for i in range(16):
        if i in skip or not _moved(pos, alive, npos, nalive, i):
            continue
        if _rho(pos[i, 0], pos[i, 1]) < rt - 0.92:
            obstacle = True
        else:
            backing = True
    return obstacle, backing


def _eval_task(args):
    (ice, pkey, params, pos, alive, shot, hammer, skills, calls, z_block, sample_ids, u0, seed,
     models_key) = args
    pt, params = _worker_ctx(ice, pkey, params)
    models = _worker_models(models_key)
    return _values(pt, params, models, ice, pos, alive, shot, hammer, skills, calls, z_block, sample_ids,
                   u0, seed)


def _values(pt, params, models, ice, pos, alive, shot, hammer, skills, calls, z_block, sample_ids, u0, seed,
            extras: bool = True):
    """Throw each call with the given normals and value the outcomes (model at the next shot,
    exact score after the last stone, else rollouts). Returns per-throw values for the thrower,
    the mean end-result distribution for the thrower and, with `extras`, made / obstacle / backing."""
    team = thrower(shot, hammer)
    n = len(sample_ids)
    out_v = np.zeros((len(calls), n))
    out_d = np.zeros((len(calls), 2 * KMAX + 1))            # P(end result k) for the thrower
    out_make = np.zeros((len(calls), n), dtype=np.bool_)
    out_obst = np.zeros(len(calls))      # share of throws that run into a stone on the way
    out_back = np.zeros(len(calls))      # share that touch a stone level with / behind the target
    use_model = shot < 15 and models.has(shot + 1)
    u_h = u0 if hammer == 0 else 1.0 - u0[::-1]              # hammer team's WP by its result
    sh, sn = skills[hammer], skills[1 - hammer]
    shooter = delivered_index(shot, hammer)
    for ci, call in enumerate(calls):
        lp = np.zeros((n, 16, 2))
        la = np.zeros((n, 16), dtype=np.bool_)
        for si, sid in enumerate(sample_ids):
            npos, nalive, _ = execute(pt, params, pos, alive, shot, hammer, call, skills[team], z_block[si])
            if extras:
                out_make[ci, si] = made(call, npos, nalive, shooter)
                ob, bk = contacts(call, pos, alive, npos, nalive, shooter)
                out_obst[ci] += ob / n
                out_back[ci] += bk / n
            if use_model:
                lp[si], la[si] = npos, nalive
                continue
            if shot == 15:
                k0 = signed_score(npos, nalive, 0)
            else:
                rng = np.random.default_rng(seed * 1_000_003 + sid)
                k0 = rollout(pt, params, npos, nalive, shot + 1, hammer, skills, rng)
            k0 = max(-KMAX, min(KMAX, k0))
            w0 = u0[k0 + KMAX]                                # WP for team 0 after this end
            kt = k0 if team == 0 else -k0                     # end result for the thrower
            out_d[ci, kt + KMAX] += 1.0 / n
            out_v[ci, si] = w0 if team == 0 else 1.0 - w0     # WP for the thrower
        if use_model:
            d = models.end_distribution(shot + 1, lp, la, hammer, (sh.line, sh.weight, sh.sweep),
                                        (sn.line, sn.weight, sn.sweep),
                                        (ice.curl_idx, ice.hoghog_idx, ice.split_idx, ice.split_type), u_h)
            wh = d @ u_h
            out_v[ci] = wh if team == hammer else 1.0 - wh
            dm = d.mean(axis=0)
            out_d[ci] = dm if team == hammer else dm[::-1]
    return out_v, out_d, out_make, out_obst, out_back


# ---------------------------------------------------------------- reply lookahead

def _reply_samples():
    """Normals for the reply search, shared by every reply candidate (common random numbers)."""
    if "reply_z" not in _W:
        n = max(n for _, n in REPLY_STAGES)
        _W["reply_z"] = (NormalSampler(dims=2 + N_SWEEP_DRAWS, seed=23).get(max(n, 64)),)
    return _W["reply_z"]


def _position_value(models, ice, pos, alive, shot: int, hammer: int, skills, u0, team: int):
    """(value, end-result distribution) for `team` of the position before `shot`, from the model,
    exactly as the one-shot search values an outcome of the previous throw."""
    u_h = u0 if hammer == 0 else 1.0 - u0[::-1]
    sh, sn = skills[hammer], skills[1 - hammer]
    d = models.end_distribution(shot, pos[None], alive[None], hammer, (sh.line, sh.weight, sh.sweep),
                                (sn.line, sn.weight, sn.sweep),
                                (ice.curl_idx, ice.hoghog_idx, ice.split_idx, ice.split_type), u_h)[0]
    wh = float(d @ u_h)
    return (wh, d) if team == hammer else (1.0 - wh, d[::-1])


def _best_reply(pt, params, models, ice, pos, alive, shot: int, hammer: int, skills, u0, stages=None):
    """The thrower's best call at `shot` (successive halving on shared throws, no simulation scan;
    no guards with the last stone) and its value and end-result distribution from the last stage,
    both for the thrower. Like the live search, the best of the last stage is slightly flattered
    (winner's curse), so the lookahead errs toward a reply that is a little too good."""
    team = thrower(shot, hammer)
    stages = stages or REPLY_STAGES
    z_screen = _reply_samples()[0]
    cands = generate(pt, pos, alive, shot, hammer, team)
    if shot == 15:
        cands = [c for c in cands if c.kind != "guard"]
    if not cands:
        cands = [Call("throwaway", "throw it through (keep it clean)", 6.6, 34, True, 0, 1)]
    idx = list(range(len(cands)))
    score: dict[int, tuple] = {}
    for keep, n in stages:
        if keep is not None:
            idx = sorted(idx, key=lambda i: -score[i][0])[:keep]
        v, d, *_ = _values(pt, params, models, ice, pos, alive, shot, hammer, skills, [cands[i] for i in idx],
                           z_screen[:n], list(range(n)), u0, 5, extras=False)
        for r, i in enumerate(idx):
            vm = float(v[r].mean())
            score[i] = (vm + 0.002 * float(d[r] @ KS), vm, d[r])
    best = max(idx, key=lambda i: score[i][0])
    return score[best][1], score[best][2]


def _reply_task(args):
    """For each throw (row of z_rows) of `call`: the one-shot value of the outcome (model at the next
    shot) and the value after the opponent's best reply, both for the thrower, and the change in
    the end-result distribution. Their difference corrects the one-shot value (see Searcher.two_ply)."""
    (ice, pkey, params, pos, alive, shot, hammer, skills, call, z_rows, u0, models_key, *rest) = args
    stages = rest[0] if rest else None
    pt, params = _worker_ctx(ice, pkey, params)
    models = _worker_models(models_key)
    team = thrower(shot, hammer)
    vals = np.zeros((len(z_rows), 2))
    dd = np.zeros((len(z_rows), 2 * KMAX + 1))
    for j, z in enumerate(z_rows):
        npos, nalive, _ = execute(pt, params, pos, alive, shot, hammer, call, skills[team], z)
        v1, d1 = _position_value(models, ice, npos, nalive, shot + 1, hammer, skills, u0, team)
        vr, dr = _best_reply(pt, params, models, ice, npos, nalive, shot + 1, hammer, skills, u0, stages)
        vals[j] = (v1, 1.0 - vr)
        dd[j] = dr[::-1] - d1
    return vals, dd


def miss_variants(call: Call) -> list[Call]:
    """The same call with each of the other 8 miss sides (line tolerance left / centre / right x
    weight tolerance light / neutral / heavy). meta['default_tol'] keeps the call's original setting."""
    if call.kind == "throwaway":
        return []
    out = []
    for lt in (-1, 0, 1):
        for wt in (0, 1, 2):
            if (lt, wt) == (int(call.line_tol), int(call.weight_tol)):
                continue
            meta = dict(call.meta or {})
            meta.setdefault("default_tol", (int(call.line_tol), int(call.weight_tol)))
            out.append(dataclasses.replace(call, line_tol=lt, weight_tol=wt, meta=meta))
    return out


TAP_BACK_FT = 1.0     # a tap or raise counts once the stone has gone this far


def made(call: Call, pos, alive, shooter: int) -> bool:
    """Did the shot do what it was called to do (for 'make %')?"""
    if call.kind == "guard" and call.target_stone >= 0:       # a cover guard: on its stone's line, in front
        j = call.target_stone
        if not (alive[shooter] and alive[j]):
            return False
        hx, hy = 0.0, 126.0
        dx, dy = pos[j, 0] - hx, pos[j, 1] - hy
        L = math.hypot(dx, dy)
        ux, uy = dx / L, dy / L
        sx, sy = pos[shooter, 0] - hx, pos[shooter, 1] - hy
        along = sx * ux + sy * uy
        return along < L - 2.0 and abs(sx * uy - sy * ux) <= 0.6
    if call.kind in ("draw", "come-around", "guard"):
        if not alive[shooter]:
            return False
        tol = 2.0 if call.kind == "guard" else 1.25
        return math.hypot(pos[shooter, 0] - call.target[0], pos[shooter, 1] - call.target[1]) <= tol
    if call.kind == "freeze":
        j = call.target_stone
        return alive[shooter] and alive[j] and math.hypot(*(pos[shooter] - pos[j])) <= 0.92 + 0.35
    meta = call.meta or {}
    if call.kind in ("hit", "peel"):
        j = call.target_stone
        if meta.get("combo") == "roll to cover":     # out, and the shooter where it was meant to hide
            sp = meta.get("spot")
            return not alive[j] and alive[shooter] and sp is not None and \
                math.hypot(pos[shooter, 0] - sp[0], pos[shooter, 1] - sp[1]) <= 1.5
        return not alive[j]
    if call.kind in ("tap", "raise"):
        j = call.target_stone
        sp = meta.get("spot")
        if sp is not None:                            # a raise to a named spot
            return alive[j] and math.hypot(pos[j, 0] - sp[0], pos[j, 1] - sp[1]) <= 1.5
        if call.kind == "tap":
            # "tap back" one of their stones: it ends at least TAP_BACK_FT further back, or out of
            # play. (At tap weight a clean nose hit carries a house stone just over the back line,
            # so a rule that asked for it to stay in play failed the perfect throw.)
            return not alive[j] or pos[j, 1] <= call.target[1] - TAP_BACK_FT
        # a raise of our own stone: moved at least a foot and still in play
        return alive[j] and math.hypot(pos[j, 0] - call.target[0], pos[j, 1] - call.target[1]) > TAP_BACK_FT
    if call.kind == "split":
        j = call.target_stone
        return alive[j] and alive[shooter] and in_house(pos[j, 0], pos[j, 1]) and \
            in_house(pos[shooter, 0], pos[shooter, 1])
    if call.kind == "tick":
        j = call.target_stone
        return alive[j] and abs(pos[j, 0] - call.target[0]) >= 1.0
    if call.kind == "throwaway":
        return not alive[shooter]
    if call.kind in ("double", "triple", "runback"):
        stones = (call.meta or {}).get("stones", ())
        return bool(stones) and all(not alive[j] for j in stones)
    return False


# ---------------------------------------------------------------- the searcher

@dataclass
class Scored:
    call: Call
    wp: float
    n: int
    make: float
    dist: np.ndarray            # P(end result = k) for the thrower, k = -8..8
    clip: float = 0.0           # share of throws that run into a stone on the way (obstacle)
    backing: float = 0.0        # share that touch a stone level with / behind the target
    depth: int = 1              # 2: the value allows for the opponent's best reply
    miss_gain: float = 0.0      # win chance gained by this miss side over the call's default one
    tie_note: str = ""          # why a level call was preferred to the best one (near-tie rule)

    @property
    def default_tol(self) -> tuple | None:
        """The call's default (line, weight) tolerance when the search picked another miss side."""
        return (self.call.meta or {}).get("default_tol")

    def odds(self, hammer_team: bool) -> dict:
        d = self.dist
        def p(lo, hi):
            return float(d[lo + KMAX:hi + KMAX + 1].sum())
        if hammer_team:
            return {"score 2+": p(2, KMAX), "take 1": p(1, 1), "blank": p(0, 0), "stolen": p(-KMAX, -1)}
        return {"steal": p(1, KMAX), "force 1": p(-1, -1), "blank": p(0, 0), "give up 2+": p(-KMAX, -2)}


def near_tie_pick(scored: list[Scored]) -> list[Scored]:
    """Strong teams take the higher-percentage shot when two calls are worth the same. Among the
    calls valued on the same throws as the best and within NEAR_TIE of its win chance, one that is
    NEAR_TIE_MAKE easier to make goes first (with a note saying why). Otherwise unchanged."""
    for s in scored:
        s.tie_note = ""
    if len(scored) < 2:
        return list(scored)
    best = scored[0]
    level = [s for s in scored[1:] if s.n == best.n and s.depth == best.depth and best.wp - s.wp < NEAR_TIE
             and s.make >= best.make + NEAR_TIE_MAKE and s.call.name != best.call.name]
    if not level:
        return list(scored)
    pick = max(level, key=lambda s: (s.make, s.wp))
    pick.tie_note = (f"Level on win chance with {best.call.name} ({100 * (best.wp - pick.wp):.1f}% apart) "
                     f"and easier to make ({100 * pick.make:.0f}% vs {100 * best.make:.0f}%), so it goes first.")
    return [pick] + [s for s in scored if s is not pick]


def _ignore_sigint():
    """Workers ignore Ctrl-C; the main process shuts the pool down cleanly. If the main process is
    killed instead (no clean shutdown), the workers would wait for work for ever, each holding its
    models in memory: every worker also watches for its parent going away and then exits."""
    import signal
    import threading
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    parent = os.getppid()

    def watch():
        while os.getppid() == parent:
            time.sleep(2.0)
        os._exit(0)

    threading.Thread(target=watch, daemon=True, name="parent-watch").start()


class Searcher:
    def __init__(self, workers: int | None = None, models_dir: str | None = None, use_models: bool = True,
                 miss_side: bool = True, lookahead: bool = True, near_tie: bool = False):
        """`use_models=False` is engine v1 (rollouts and the hand-set win table), for comparisons.
        `miss_side`, `lookahead` and `near_tie` switch the 2026-12-12 refinements (see choose); the
        near-tie rule is off by default since 2026-12-13 (see NEAR_TIE)."""
        self.workers = workers or max(1, (os.cpu_count() or 2) - 1)
        if models_dir is None and os.path.isdir(DEFAULT_MODELS):
            models_dir = DEFAULT_MODELS
        self.models_dir = models_dir   # None: use DEFAULT_MODELS whenever it exists
        self.use_models = use_models
        self.miss_side = miss_side
        self.lookahead = lookahead
        self.near_tie = near_tie
        self.pool = self._new_pool()
        self.sampler = NormalSampler(dims=2 + N_SWEEP_DRAWS, seed=7)
        self.fresh = NormalSampler(dims=2 + N_SWEEP_DRAWS, seed=17)   # independent throws (confirmations)
        self._pt_key = None
        self._pt = None

    def _new_pool(self) -> ProcessPoolExecutor:
        return ProcessPoolExecutor(max_workers=self.workers, mp_context=mp.get_context("spawn"),
                                   initializer=_ignore_sigint)

    def restart_pool(self):
        """A fresh set of workers. After a worker dies the old pool refuses every later task
        (BrokenProcessPool), so the engine calls this before it searches again."""
        try:
            self.pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        self.pool = self._new_pool()

    def close(self):
        self.pool.shutdown(cancel_futures=True)

    def models_key(self):
        """(directory, newest .npz mtime): changes when models are added, so workers reload
        and freshly downloaded models are used without restarting the engine."""
        if not self.use_models:
            return (None, 0.0)
        return models_key(self.models_dir)

    def win_table(self, sit: Situation) -> WinProb:
        """Game win probability for this game's two teams and ice (from the models when present)."""
        return win_table(self.models_key(), sit.skills, sit.ice)

    def using_models(self, shot: int) -> bool:
        d = self.models_key()[0]
        return d is not None and os.path.exists(os.path.join(d, f"v{shot + 1:02d}.npz"))

    def path_table(self, sit: Situation) -> PathTable:
        key = (sit.ice.curl_idx, sit.ice.hoghog_idx, sit.ice.split_idx, sit.ice.split_type,
               sit.skills[0].sweep, sit.skills[1].sweep)
        if key != self._pt_key:
            self._pt_key = key
            self._pt = PathTable(sit.params(), stride=4)
        return self._pt

    def evaluate(self, sit: Situation, calls: list[Call], n: int, seed: int = 1, fresh: bool = False,
                 sampler: NormalSampler | None = None):
        """Mean value etc. for each call using the first n shared samples (`fresh`: an independent set;
        `sampler`: another set again, e.g. engine/ablation.py's rescoring)."""
        params = sit.params()
        pkey = tuple(np.round(params, 6))
        wpt = self.win_table(sit)
        team0_diff = sit.score[0] - sit.score[1]
        u0 = wpt.end_value_vector(0, sit.end, team0_diff, sit.hammer)
        z = (sampler or (self.fresh if fresh else self.sampler)).get(n)
        # split the calls into ~3 tasks per worker of similar size
        per = max(1, int(math.ceil(len(calls) * n / (self.workers * 3))))
        groups, cur, cur_n = [], [], 0
        for ci in range(len(calls)):
            cur.append(ci)
            cur_n += n
            if cur_n >= per:
                groups.append(cur)
                cur, cur_n = [], 0
        if cur:
            groups.append(cur)
        futs = []
        mkey = self.models_key()
        for g in groups:
            args = (sit.ice, pkey, params, sit.pos, sit.alive, sit.shot, sit.hammer, sit.skills,
                    [calls[ci] for ci in g], z[:n], list(range(n)), u0, seed, mkey)
            futs.append((g, self.pool.submit(_eval_task, args)))
        V = np.zeros((len(calls), n))
        D = np.zeros((len(calls), 2 * KMAX + 1))
        M = np.zeros((len(calls), n), dtype=np.bool_)
        OB = np.zeros(len(calls))
        BK = np.zeros(len(calls))
        for g, f in futs:
            v, d, m, ob, bk = f.result()
            for row, ci in enumerate(g):
                V[ci], D[ci], M[ci], OB[ci], BK[ci] = v[row], d[row], m[row], ob[row], bk[row]
        return V, D, M, OB, BK

    # stats rows: [rank score, n, make, dist, value, obstacle, backing, depth, miss gain]
    def _run(self, sit: Situation, calls: list[Call], stats: dict, idx: list[int], n: int):
        V, D, M, OB, BK = self.evaluate(sit, [calls[ci] for ci in idx], n)
        for row, ci in enumerate(idx):
            v = float(V[row].mean())
            # rank by win probability; expected end score breaks ties (e.g. a decided game)
            stats[ci] = [v + 0.002 * float(D[row] @ KS), n, float(M[row].mean()), D[row], v,
                         float(OB[row]), float(BK[row]), 1, 0.0]

    def can_look_ahead(self, sit: Situation) -> bool:
        """The stones in LOOKAHEAD_SHOTS (stone 15), with the models the one-shot values and the reply
        search use."""
        if not (self.lookahead and sit.shot in LOOKAHEAD_SHOTS):
            return False
        d = self.models_key()[0]
        need = [sit.shot + 1] + ([sit.shot + 2] if sit.shot + 2 <= 15 else [])
        return d is not None and all(os.path.exists(os.path.join(d, f"v{k:02d}.npz")) for k in need)

    def choose(self, sit: Situation, budget_s: float = 10.0, top: int = 3,
               extra_calls: list[Call] | None = None) -> list[Scored]:
        """Successive halving over the candidate calls on shared throws (4, 16, 48), then the best 3
        different calls, plus the user's own call when given, on 128 throws. On the way into that last
        stage each finalist's 8 other miss sides are screened (miss_side); on LOOKAHEAD_SHOTS (stone 15)
        the final values allow for the opponent's best reply (lookahead); with near_tie (off by
        default) a level but clearly easier call then goes first. Returns the calls ranked, the
        most-thrown first."""
        t0 = time.time()
        pt = self.path_table(sit)
        calls = generate(pt, sit.pos, sit.alive, sit.shot, sit.hammer, sit.team, combos=True)
        if extra_calls:
            calls = calls + list(extra_calls)
        must = [ci for ci in range(len(calls)) if extra_calls and calls[ci] in extra_calls]
        stats: dict[int, list] = {}
        alive_idx = list(range(len(calls)))
        complete = True
        for keep, n in ((None, 4), (24, 16), (8, 48)):
            if keep is not None:
                order = sorted(alive_idx, key=lambda ci: -stats[ci][0])
                alive_idx = list(dict.fromkeys(order[:keep] + must))
            if time.time() - t0 > budget_s and stats:
                complete = False
                break
            self._run(sit, calls, stats, alive_idx, n)
        if complete and time.time() - t0 <= budget_s:
            self._final_stage(sit, calls, stats, alive_idx, must)
        ranked = sorted(stats.items(), key=lambda kv: (-kv[1][1], -kv[1][7], -kv[1][0]))
        # clamp: the value nets can land a hair outside [0, 1] in decided games ("-0%")
        out = [Scored(calls[ci], min(1.0, max(0.0, s[4])), s[1], s[2], s[3], s[5], s[6], s[7], s[8])
               for ci, s in ranked]
        if self.near_tie and not extra_calls:
            out = near_tie_pick(out)
        keep = out[:top]
        for s in out[top:]:          # the user's own call is always reported, whatever its rank
            if extra_calls and s.call in extra_calls:
                keep.append(s)
        return keep

    def _final_stage(self, sit: Situation, calls: list[Call], stats: dict, alive_idx: list[int], must: list[int]):
        finalists, seen = [], set()
        for ci in sorted(alive_idx, key=lambda ci: -stats[ci][0]):
            if ci in must or calls[ci].name in seen:
                continue
            seen.add(calls[ci].name)
            finalists.append(ci)
            if len(finalists) == 3:
                break
        pairs: dict[int, int] = {}            # finalist -> its best other miss side, if promising
        if self.miss_side and finalists:
            var_idx, owner = [], []
            for ci in finalists:
                for v in miss_variants(calls[ci]):
                    calls.append(v)
                    var_idx.append(len(calls) - 1)
                    owner.append(ci)
            if var_idx:
                # the finalists' own numbers are from the same 48 throws, so these are paired comparisons
                self._run(sit, calls, stats, var_idx, MISS_SCREEN_N)
                cand = {}
                for ci in finalists:
                    mine = [vi for vi, o in zip(var_idx, owner) if o == ci]
                    if mine:
                        best = max(mine, key=lambda vi: stats[vi][0])
                        if stats[best][0] > stats[ci][0]:
                            cand[ci] = best
                for vi in var_idx:
                    del stats[vi]
                if cand:              # confirm each on fresh throws: base and variant, paired
                    order = [x for ci, vi in cand.items() for x in (ci, vi)]
                    V, *_ = self.evaluate(sit, [calls[x] for x in order], MISS_CONFIRM_N, fresh=True)
                    for j, (ci, vi) in enumerate(cand.items()):
                        gain = miss_gain_confirmed(V[2 * j], V[2 * j + 1])
                        if gain is not None:
                            pairs[ci] = (vi, gain)
        for ci, (vi, gain) in pairs.items():
            finalists[finalists.index(ci)] = vi
        self._run(sit, calls, stats, finalists + list(must), 128)
        for ci, (vi, gain) in pairs.items():
            stats[vi][8] = gain
            stats.pop(ci, None)
        if self.can_look_ahead(sit):
            idx = finalists + list(must)
            for ci, (dv, dd) in zip(idx, self.two_ply(sit, [calls[ci] for ci in idx])):
                s = stats[ci]
                d = np.clip(s[3] + dd, 0.0, None)
                d = d / d.sum() if d.sum() > 0 else s[3]
                s[3], s[4], s[7] = d, s[4] + dv, 2
                s[0] = s[4] + 0.002 * float(d @ KS)

    def two_ply(self, sit: Situation, calls: list[Call], n_out: int = LOOKAHEAD_N) -> list[tuple[float, np.ndarray]]:
        """For each call: how much its value (and end-result distribution) moves when the opponent's
        best reply is searched instead of being left to the model, averaged over the first n_out of the
        128 shared throws. Added to the one-shot value on all 128 throws, that's a difference estimator:
        the per-throw corrections vary far less than the values themselves."""
        params = sit.params()
        pkey = tuple(np.round(params, 6))
        u0 = self.win_table(sit).end_value_vector(0, sit.end, sit.score[0] - sit.score[1], sit.hammer)
        z = self.sampler.get(128)[:n_out]
        mkey = self.models_key()
        chunk = max(1, int(math.ceil(len(calls) * n_out / (self.workers * 3))))
        futs = []
        for ci, call in enumerate(calls):
            for a in range(0, n_out, chunk):
                args = (sit.ice, pkey, params, sit.pos, sit.alive, sit.shot, sit.hammer, sit.skills, call,
                        z[a:a + chunk], u0, mkey)
                futs.append((ci, self.pool.submit(_reply_task, args)))
        vals: list[list] = [[] for _ in calls]
        dds: list[list] = [[] for _ in calls]
        for ci, f in futs:
            v, dd = f.result()
            vals[ci].append(v)
            dds[ci].append(dd)
        out = []
        for ci in range(len(calls)):
            v = np.concatenate(vals[ci])
            out.append((float((v[:, 1] - v[:, 0]).mean()), np.concatenate(dds[ci]).mean(axis=0)))
        return out

    def rescore(self, sit: Situation, scored: list[Scored], n: int = 128) -> list[Scored]:
        """Bring calls that dropped out of the search early up to the same n shared throws (and the
        same reply lookahead), so cards shown side by side are compared on equal terms."""
        todo = [i for i, s in enumerate(scored) if s.n < n]
        if not todo:
            return list(scored)
        V, D, M, OB, BK = self.evaluate(sit, [scored[i].call for i in todo], n)
        out = list(scored)
        for row, i in enumerate(todo):
            out[i] = Scored(scored[i].call, float(V[row].mean()), n, float(M[row].mean()), D[row],
                            float(OB[row]), float(BK[row]), 1, scored[i].miss_gain)
        if any(s.depth == 2 for s in scored) and self.can_look_ahead(sit):
            for i, (dv, dd) in zip(todo, self.two_ply(sit, [out[i].call for i in todo])):
                d = np.clip(out[i].dist + dd, 0.0, None)
                out[i] = dataclasses.replace(out[i], wp=out[i].wp + dv, depth=2,
                                             dist=d / d.sum() if d.sum() > 0 else out[i].dist)
        for i in todo:
            out[i].wp = min(1.0, max(0.0, out[i].wp))
        return out

    def better_miss_side(self, sit: Situation, mine: Scored) -> Scored | None:
        """Your call with its best other miss side when that beats your setting by MISS_MARGIN on the
        same 128 throws (one-shot values); None otherwise. Its miss_gain is the win chance gained."""
        if not self.miss_side:
            return None
        vs = miss_variants(mine.call)
        if not vs:
            return None
        V, D, *_ = self.evaluate(sit, vs, MISS_SCREEN_N)
        rank = V.mean(axis=1) + 0.002 * (D @ KS)
        best = vs[int(np.argmax(rank))]
        V, D, M, OB, BK = self.evaluate(sit, [mine.call, best], MISS_CONFIRM_N, fresh=True)
        gain = miss_gain_confirmed(V[0], V[1])
        if gain is None:
            return None
        return Scored(best, min(1.0, max(0.0, mine.wp + gain)), 128, float(M[1].mean()), D[1], float(OB[1]),
                      float(BK[1]), mine.depth, gain)

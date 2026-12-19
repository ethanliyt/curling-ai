"""Shots found by simulation: doubles, triples, runbacks, and the finer plays.

A perfect throw is simulated across a fine sweep of broom positions and each result is
classified by what happened to the stones and which stone the shooter touched first.

At hit weights (control, normal, peel):
- triple: three or more of their stones out;
- runback: the first stone touched (one of ours, or a guard) is driven back and one of their
  stones beyond it goes out; a "runback double" when the stone run back is theirs and goes too;
- double: two of their stones out;
- roll to cover: one of their stones out and the shooter rolls to a spot in the house that a
  straight takeout can't reach on either turn (it is hidden behind another stone).
At light weights (draw weight to the back eight, and tap weight), around each candidate stone:
- raise: one of ours is pushed into the house (at an angle or on the nose), named by where it
  ends up;
- split: one of ours is pushed into the house and the shooter stays in the house too, at least
  2 ft to the side of it;
- tick: one of their guards is moved at least a foot to the side but stays in play (illegal on a
  centre-line free guard before the 6th stone: the no-tick rule).
Neighbouring brooms with the same result form a window. Its middle is the call (the most room
for error on either side) and its width says how makeable the shot is.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import constants as C
from .physics import SWEEP_NONE, Position, throw
from .rules import delivered_index, in_house, is_guard, pin_distance, protected_guards, thrower
from .shots import HIT_WEIGHTS, W_CONTROL, W_NORMAL, W_PEEL, W_TAP, Call, _house_zone, stone_label

MULTI_KINDS = ("double", "triple", "runback")          # call kinds that take out several stones
SCAN_KINDS = MULTI_KINDS + ("split", "tick")            # call kinds only the scan produces
W_DRAW_BACK8 = 18                                       # "9 back 8ft"
LIGHT_WEIGHTS = {W_DRAW_BACK8: "draw weight", W_TAP: "tap weight"}
_COMBO_RESULTS = ("double", "triple", "runback", "runback double")


def _rho(p) -> float:
    return math.hypot(float(p[0]), float(p[1]) - 126.0)


@dataclass(frozen=True)
class Result:
    kind: str            # see the module docstring; "" = nothing special
    first: int           # first stone the shooter touches (-1: none)
    out: tuple           # their stones knocked out (sorted)
    own_out: tuple       # our stones knocked out (sorted)
    own_first: bool = False   # the stone touched first is ours (a raise takeout, raise or split)
    extra: tuple = ()    # roll to cover: (cover stone,); raise: (zone,); tick: (side,)


NONE = Result("", -1, (), ())


def key(r: Result) -> tuple:
    """What makes two results 'the same shot' (doubles don't care which stone is touched first)."""
    if r.kind in _COMBO_RESULTS:
        return (r.kind, r.out, r.extra)
    return (r.kind, r.first, r.out, r.extra)


@dataclass
class Window:
    w: int
    cw: bool
    res: Result
    lo: float
    hi: float
    step: float

    @property
    def centre(self) -> float:
        return 0.5 * (self.lo + self.hi)

    @property
    def width(self) -> float:
        return self.hi - self.lo + self.step

    def contains(self, bx: float) -> bool:
        return self.lo - 0.5 * self.step <= bx <= self.hi + 0.5 * self.step


def covered_by(pt, pos, alive, i: int) -> int:
    """The stone that hides stone i from a straight takeout: a nose hit at normal weight runs
    into it first on both turns. -1 if either turn has a clear path."""
    cover = -1
    for cw in (False, True):
        bx = pt.broom_for_hit(W_NORMAL, cw, pos[i], 0.0)
        if bx is None:
            continue
        b = pt.first_blocker(W_NORMAL, cw, bx, pos, alive, ignore=(i,), until_rho=_rho(pos[i]) - 0.5)
        if b < 0:
            return -1
        cover = b if cover < 0 else cover
    return cover


def classify(pt, pos, alive, apos, aalive, team: int, w: int, cw: bool, bx: float, shooter: int) -> Result:
    """A hit-weight result: double, triple, runback, roll to cover, or nothing special."""
    opp = 1 - team
    removed = [i for i in range(16) if alive[i] and not aalive[i]]
    out = tuple(sorted(i for i in removed if i // 8 == opp))
    own = tuple(sorted(i for i in removed if i // 8 == team))
    if not out:
        return Result("", -1, out, own)
    first = pt.first_blocker(w, cw, bx, pos, alive)
    kind = ""
    if len(out) >= 3:
        kind = "triple"
    elif first >= 0 and (first // 8 == team or is_guard(float(pos[first, 0]), float(pos[first, 1]))) \
            and any(i != first and _rho(pos[i]) > _rho(pos[first]) + 0.5 for i in out):
        kind = "runback double" if first in out else "runback"
    elif len(out) >= 2:
        kind = "double"
    elif first == out[0] and not own and aalive[shooter] and in_house(*apos[shooter]):
        cov = covered_by(pt, apos, aalive, shooter)
        if cov >= 0:
            return Result("roll to cover", first, out, own, False, (cov,))
    return Result(kind, first, out, own, first >= 0 and first // 8 == team)


def classify_light(pt, pos, alive, apos, aalive, team: int, w: int, cw: bool, bx: float, shooter: int,
                   prot=(), keep_illegal: bool = False) -> Result:
    """A light-weight result: raise, split, tick, or nothing special."""
    first = pt.first_blocker(w, cw, bx, pos, alive)
    if first < 0 or not aalive[first]:
        return NONE
    removed = [i for i in range(16) if alive[i] and not aalive[i]]
    if any(i != shooter for i in removed):
        return NONE               # something was knocked out: the hit scan names takeouts
    fx, fy = float(pos[first, 0]), float(pos[first, 1])
    ax, ay = float(apos[first, 0]), float(apos[first, 1])
    if first // 8 == team:
        before, after = pin_distance(fx, fy), pin_distance(ax, ay)
        if after >= C.HOUSE_EDGE or after > before - 1.0:
            return NONE
        sx, sy = float(apos[shooter, 0]), float(apos[shooter, 1])
        if aalive[shooter] and in_house(sx, sy) and abs(sx - ax) >= 2.0:
            return Result("split", first, (), (), True)
        return Result("raise", first, (), (), True, (_house_zone(ax, ay),))
    if not is_guard(fx, fy):
        return NONE
    dx, dy = ax - fx, ay - fy
    if abs(dx) < 1.0 or abs(dx) < 0.5 * abs(dy):
        return NONE
    if not keep_illegal and first in prot and abs(fx) <= C.CENTRE_LINE_TOUCH < abs(ax):
        return NONE               # no-tick rule
    return Result("tick", first, (), (), False, ("left" if dx < 0 else "right",))


def _before(pos, alive, shooter) -> Position:
    b = Position()
    b.pos[:] = pos
    b.alive[:] = alive
    b.alive[shooter] = False
    return b


def _is_light(w: int) -> bool:
    return w <= W_TAP + 2


def outcome(pt, params, pos, alive, shot: int, hammer: int, w: int, cw: bool, bx: float,
            keep_illegal: bool = True) -> Result:
    """Classify one perfect throw (hit-weight results first; light weights also try the finer plays)."""
    sh = delivered_index(shot, hammer)
    team = thrower(shot, hammer)
    b = _before(pos, alive, sh)
    out, _, _ = throw(b, sh, float(bx), C.DF[w], cw, params)
    r = classify(pt, b.pos, b.alive, out.pos, out.alive, team, w, cw, float(bx), sh)
    if r.kind or not _is_light(w):
        return r
    prot = protected_guards(pos, alive, shot, hammer)
    return classify_light(pt, b.pos, b.alive, out.pos, out.alive, team, w, cw, float(bx), sh, prot, keep_illegal)


def _windows(pt, params, b, sh, team, w, cw, brooms, prot, light: bool, keep_illegal: bool) -> list[Window]:
    wins: list[Window] = []
    cur = None
    step = float(brooms[1] - brooms[0]) if len(brooms) > 1 else 1 / 12
    for bx in brooms:
        out, _, _ = throw(b, sh, float(bx), C.DF[w], cw, params)
        if light:
            r = classify_light(pt, b.pos, b.alive, out.pos, out.alive, team, w, cw, float(bx), sh, prot, keep_illegal)
            ok = bool(r.kind)
        else:
            r = classify(pt, b.pos, b.alive, out.pos, out.alive, team, w, cw, float(bx), sh)
            ok = bool(r.kind) and (keep_illegal or not (set(r.out) & set(prot)))
        k = key(r) if ok else None
        if cur is not None and k == key(cur.res):
            cur.hi = float(bx)
            continue
        if cur is not None:
            wins.append(cur)
        cur = Window(w, cw, r, float(bx), float(bx), step) if k else None
    if cur is not None:
        wins.append(cur)
    return wins


def scan(pt, params, pos, alive, shot: int, hammer: int, weights, cws, lo: float = -7.0, hi: float = 7.0,
         step: float = 1 / 12, keep_illegal: bool = False) -> list[Window]:
    """Windows of brooms giving the same hit-weight result. Results that knock out a free guard
    before stone 6 (5-rock rule: everything is put back) are dropped unless keep_illegal."""
    team = thrower(shot, hammer)
    sh = delivered_index(shot, hammer)
    b = _before(pos, alive, sh)
    opp_in = sum(1 for i in range(16) if b.alive[i] and i // 8 != team)
    others = sum(1 for i in range(16) if b.alive[i])
    if opp_in == 0 or others < 2:
        return []
    prot = protected_guards(pos, alive, shot, hammer)
    brooms = np.arange(lo, hi + 1e-9, step)
    wins: list[Window] = []
    for w in weights:
        for cw in cws:
            wins += _windows(pt, params, b, sh, team, w, cw, brooms, prot, False, keep_illegal)
    return wins


def light_targets(pos, alive, team: int) -> list[int]:
    """Stones worth a raise / split (ours in front of the tee, off the button) or a tick (their guards)."""
    out = []
    for i in range(16):
        if not alive[i] or pos[i, 1] > 40.0:
            continue
        x, y = float(pos[i, 0]), float(pos[i, 1])
        if i // 8 == team:
            if y > -1.0 and pin_distance(x, y) > 1.2:
                out.append(i)
        elif is_guard(x, y):
            out.append(i)
    return out


def light_scan(pt, params, pos, alive, shot: int, hammer: int, weights=tuple(LIGHT_WEIGHTS), cws=(False, True),
               step: float = 1 / 16, half: float = 1.2, targets=None, keep_illegal: bool = False) -> list[Window]:
    """Windows for raises, splits and ticks: brooms within `half` ft of a nose hit on each target."""
    team = thrower(shot, hammer)
    sh = delivered_index(shot, hammer)
    b = _before(pos, alive, sh)
    prot = protected_guards(pos, alive, shot, hammer)
    tg = light_targets(b.pos, b.alive, team) if targets is None else targets
    wins: list[Window] = []
    for i in tg:
        for w in weights:
            for cw in cws:
                b0 = pt.broom_for_hit(w, cw, b.pos[i], 0.0)
                if b0 is None or abs(b0) > 7.0:
                    continue
                brooms = np.arange(b0 - half, b0 + half + 1e-9, step)
                wins += _windows(pt, params, b, sh, team, w, cw, brooms, prot, True, keep_illegal)
    return wins


def name(res: Result) -> str:
    labs = [stone_label(i) for i in res.out]
    if res.kind == "triple":
        return "triple: " + ", ".join(labs[:-1]) + " and " + labs[-1]
    if res.kind in ("runback", "runback double"):
        tgt = [stone_label(i) for i in res.out if i != res.first]
        if res.own_first:
            return f"raise takeout: our {stone_label(res.first)} onto " + " and ".join(tgt)
        return f"{res.kind}: {stone_label(res.first)} onto " + " and ".join(tgt)
    if res.kind == "double":
        return f"double: {labs[0]} and {labs[1]}"
    if res.kind == "roll to cover":
        return f"hit {labs[0]} and roll behind {stone_label(res.extra[0])}"
    if res.kind == "raise":
        return f"raise our {stone_label(res.first)} to the {res.extra[0]}"
    if res.kind == "split":
        return f"split: our {stone_label(res.first)} and the shooter both into the house"
    if res.kind == "tick":
        return f"tick their {stone_label(res.first)} to the {res.extra[0]}"
    return ""


def call_kind(res: Result) -> str:
    if res.kind.startswith("runback"):
        return "runback"
    if res.kind == "roll to cover":
        return "hit"
    return res.kind


def _weight_name(w: int) -> str:
    return HIT_WEIGHTS.get(w) or LIGHT_WEIGHTS.get(w) or C.WEIGHT_NAMES[w]


def _spots(pt, params, pos, alive, shot, hammer, win: Window) -> dict:
    """Where a perfect throw at the window's middle leaves the stones the call is judged on."""
    r = win.res
    if r.kind not in ("raise", "roll to cover"):
        return {}
    sh = delivered_index(shot, hammer)
    b = _before(pos, alive, sh)
    out, _, _ = throw(b, sh, win.centre, C.DF[win.w], win.cw, params)
    j = r.first if r.kind == "raise" else sh
    if not out.alive[j]:
        return {}
    return {"spot": (float(out.pos[j, 0]), float(out.pos[j, 1]))}


def combo_calls(pt, pos, alive, shot: int, hammer: int, min_width: float = 2 / 12) -> list[Call]:
    """Every simulation-found call the AI can consider: the widest window per result and turn,
    over control, normal and peel weight (doubles, triples, runbacks, rolls to cover) and over
    draw and tap weight (raises, splits, ticks); at least `min_width` wide (default 2 inches)."""
    wins = scan(pt, pt.params, pos, alive, shot, hammer, (W_CONTROL, W_NORMAL, W_PEEL), (False, True))
    wins += light_scan(pt, pt.params, pos, alive, shot, hammer)
    best: dict[tuple, Window] = {}
    for win in wins:
        if win.width < min_width - 1e-9:
            continue
        k = (key(win.res), win.cw)
        if k not in best or win.width > best[k].width:
            best[k] = win
    calls = []
    for win in best.values():
        r = win.res
        target = (float(pos[r.first, 0]), float(pos[r.first, 1])) if r.first >= 0 else ()
        meta = {"stones": r.out, "combo": r.kind, "window": win.width}
        meta.update(_spots(pt, pt.params, pos, alive, shot, hammer, win))
        if r.kind == "roll to cover":
            meta["cover"] = r.extra[0]
        calls.append(Call(call_kind(r), f"{name(r)} ({_weight_name(win.w)})", win.centre, win.w, win.cw, 0,
                          C.default_weight_tolerance(win.w), SWEEP_NONE, 0.0, target, r.first, meta))
    return calls


def window_at(pt, params, pos, alive, shot: int, hammer: int, w: int, cw: bool, bx: float, res: Result,
              reach: float = 1.0, step: float = 1 / 48) -> Window | None:
    """The window of brooms (same weight and turn) around `bx` that give the same result `res`."""
    if res.kind in ("raise", "split", "tick"):
        sh = delivered_index(shot, hammer)
        b = _before(pos, alive, sh)
        brooms = np.arange(bx - reach, bx + reach + 1e-9, step)
        wins = _windows(pt, params, b, sh, thrower(shot, hammer), w, cw, brooms,
                        protected_guards(pos, alive, shot, hammer), True, True)
    else:
        wins = scan(pt, params, pos, alive, shot, hammer, (w,), (cw,), bx - reach, bx + reach, step,
                    keep_illegal=True)
    for win in wins:
        if key(win.res) == key(res) and win.contains(bx):
            return win
    return None


def nearby(pt, params, pos, alive, shot: int, hammer: int, w: int, cw: bool, bx: float,
           reach: float = 0.5, step: float = 1 / 48) -> Window | None:
    """The closest multi-stone window within `reach` ft of `bx` (same weight and turn)."""
    wins = scan(pt, params, pos, alive, shot, hammer, (w,), (cw,), bx - reach, bx + reach, step)
    wins = [x for x in wins if x.width >= 1 / 12 - 1e-9 and x.res.kind != "roll to cover"]
    if not wins:
        return None
    return min(wins, key=lambda x: min(abs(bx - x.lo), abs(bx - x.hi)))

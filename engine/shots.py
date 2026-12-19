"""The call library: the curling vocabulary the AI thinks and explains in.

Each Call is a concrete shot the game can execute (broom x, weight index, handle, tolerances,
sweep plan) plus a human name. Candidates are generated per position with PathTable lookups
and filtered for a clear path and rule legality.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import constants as C
from .paths import PathTable
from .physics import SWEEP_NONE, SWEEP_WEIGHT
from .rules import in_house, is_guard, pin_distance, protected_guards

# weight indices used for hits (see constants.WEIGHT_NAMES)
W_TAP = 22         # backline+ (102 ft): taps, raises, soft hits
W_CONTROL = 28     # control (141 ft)
W_NORMAL = 30      # normal (168 ft)
W_PEEL = 34        # peel 8 s (263 ft)
HIT_WEIGHTS = {W_TAP: "tap weight", W_CONTROL: "control weight", W_NORMAL: "normal weight", W_PEEL: "peel weight"}


@dataclass
class Call:
    kind: str                     # draw | guard | freeze | come-around | hit | peel | tap | raise | throwaway
    name: str
    broom_x: float
    weight: int
    cw: bool
    line_tol: int = 0
    weight_tol: int = 1
    sweep_mode: int = SWEEP_NONE
    sweep_target_y: float = 0.0
    target: tuple = ()            # aimed point
    target_stone: int = -1
    meta: dict = field(default_factory=dict)

    @property
    def handle(self) -> str:
        return "CW" if self.cw else "CCW"

    def to_play(self) -> dict:
        """Fields for the bridge 'play' / 'show_call' commands."""
        d = {"broom_x": round(self.broom_x * 120.0) / 120.0, "weight": int(self.weight),
             "handle": self.handle, "line_tol": int(self.line_tol), "weight_tol": int(self.weight_tol)}
        if self.sweep_mode == SWEEP_WEIGHT:
            d["sweep"] = {"mode": "weight", "target_y": float(self.sweep_target_y), "margin": 0.25}
        else:
            d["sweep"] = {"mode": "none"}
        return d


def stone_label(i: int) -> str:
    return ("Y" if i < 8 else "B") + str(i % 8 + 1)


def _side(x: float) -> str:
    if abs(x) < 0.75:
        return "centre"
    return "left" if x < 0 else "right"   # game x < 0 is shown on the left


def _house_zone(x: float, y: float) -> str:
    r = math.hypot(x, y)
    ring = "button" if r < 0.8 else "four-foot" if r < 2.46 else "eight-foot" if r < 4.46 else "twelve-foot"
    if ring == "button":
        return "button"
    vert = "top" if y > 0.5 else "back" if y < -0.5 else "side"
    return f"{vert} {ring}" if vert != "side" else f"{_side(x)} {ring}"


HOUSE_TARGETS = [(x, y) for x in (-4.5, -3.0, -1.5, 0.0, 1.5, 3.0, 4.5)
                 for y in (-4.5, -3.0, -1.5, 0.0, 1.5, 3.0, 4.5, 6.0) if math.hypot(x, y) <= 6.2]
GUARD_TARGETS = [(x, y) for y in (9.0, 12.0, 15.0, 18.0) for x in (-3.0, -1.5, 0.0, 1.5, 3.0)]
# Cover guards for our stones in the house: on the stone's line from the hack (a straight takeout's
# path), tight (just outside the house) and medium. The fixed grid above only lines up with a stone by luck.
COVER_Y = (7.5, 11.0)
HACK_Y = 126.0


def cover_spot(stone_xy, gy: float) -> tuple:
    """The point at y = gy on the line from the centre of the hack to the stone."""
    xs, ys = float(stone_xy[0]), float(stone_xy[1])
    return (xs * (HACK_Y - gy) / (HACK_Y - ys), gy)
HIT_OFFSETS = (0.0, 0.4, -0.4)


def roll_words(offset: float) -> str:
    """ " and stay" / " and roll left" / " and roll right" for a hit offset (paths.broom_for_hit):
    offset > 0 puts the shooter on the stone's smaller-x side, so it rolls toward smaller x, which
    is LEFT as shown (the same convention as _side); offset < 0 rolls right."""
    return " and stay" if offset == 0 else " and roll left" if offset > 0 else " and roll right"


def hit_name(label: str, offset: float, mine: bool = False) -> str:
    """Name of a hit on stone `label` ("hit B1 and roll left"); on one of the thrower's own stones
    it says so ("hit our own Y3 and stay"). Shared by the call library and the call reader."""
    return f"hit {'our own ' if mine else ''}{label}" + roll_words(offset)


def draw_call(pt: PathTable, target, cw: bool, kind: str, name: str, pos=None, alive=None,
              target_stone: int = -1) -> Call | None:
    w = pt.draw_weight_for(target, cw, max_short=2.0)
    if w < 0:
        return None
    bx = pt.broom_for_final(w, cw, target)
    if abs(bx) > 7.0:
        return None
    if pos is not None:
        rho_t = float(np.hypot(target[0], target[1] - 126.0))
        ignore = (target_stone,) if target_stone >= 0 else ()
        if pt.first_blocker(w, cw, bx, pos, alive, ignore=ignore, until_rho=rho_t - 0.6) >= 0:
            return None
    wt = C.default_weight_tolerance(w)
    return Call(kind, name, bx, w, cw, 0, wt, SWEEP_WEIGHT, float(target[1]), tuple(target), target_stone)


def generate(pt: PathTable, pos: np.ndarray, alive: np.ndarray, shot: int, hammer: int,
             team: int, combos: bool = False) -> list[Call]:
    """Candidate calls. `combos` adds doubles, triples and runbacks found by simulation
    (engine.combos; ~0.3 s, so only the live search asks for them)."""
    calls: list[Call] = []
    opp = 1 - team
    # --- draws into the house ------------------------------------------------------------
    for (x, y) in HOUSE_TARGETS:
        for cw in (False, True):
            c = draw_call(pt, (x, y), cw, "draw", f"draw to the {_house_zone(x, y)}", pos, alive)
            if c:
                calls.append(c)
    # --- guards ----------------------------------------------------------------------------
    for (x, y) in GUARD_TARGETS:
        kind = "centre guard" if abs(x) < 0.8 else "corner guard"
        length = "long" if y >= 16 else "medium" if y >= 11 else "tight"
        for cw in (False, True):
            c = draw_call(pt, (x, y), cw, "guard", f"{length} {kind}" + ("" if abs(x) < 0.8 else f" ({_side(x)})"), pos, alive)
            if c:
                calls.append(c)
    # --- cover guards: in front of one of our stones in the house ---------------------------------
    for i in range(team * 8, team * 8 + 8):
        if not alive[i]:
            continue
        xs, ys = pos[i]
        if ys > 6.0 or pin_distance(xs, ys) > 6.5:
            continue
        for gy in COVER_Y:
            length = "tight" if gy < 9.0 else "medium"
            for cw in (False, True):
                c = draw_call(pt, cover_spot((xs, ys), gy), cw, "guard", f"guard our {stone_label(i)} ({length})",
                              pos, alive, target_stone=i)
                if c:
                    calls.append(c)
    # --- freezes and come-arounds ------------------------------------------------------------
    for i in range(16):
        if not alive[i]:
            continue
        x, y = pos[i]
        if y < 8.0 and pin_distance(x, y) < 7.5:
            d = np.array([0.0, 126.0]) - pos[i]
            d /= np.hypot(*d)
            tgt = pos[i] + 0.95 * d
            who = "their" if i // 8 == opp else "our"
            for cw in (False, True):
                c = draw_call(pt, tgt, cw, "freeze", f"freeze to {who} {stone_label(i)}", pos, alive, target_stone=i)
                if c:
                    calls.append(c)
        if is_guard(x, y) and y > 6.0:
            for dy in (5.0, 8.0):
                tgt = (x, max(y - dy, -1.0))
                if math.hypot(*tgt) > 6.0:
                    continue
                for cw in (False, True):
                    c = draw_call(pt, tgt, cw, "come-around", f"come around {stone_label(i)} to the {_house_zone(*tgt)}", pos, alive)
                    if c:
                        calls.append(c)
        elif y < 6.5 and pin_distance(x, y) < 6.5:
            # hide behind a stone in the house: straight behind it as seen from the hack
            ray = (pos[i] - np.array([0.0, 126.0])) / np.hypot(x, y - 126.0)
            for back in (2.0, 3.5):
                tgt = pos[i] + back * ray
                if pin_distance(*tgt) > 6.0:
                    continue
                for cw in (False, True):
                    c = draw_call(pt, (float(tgt[0]), float(tgt[1])), cw, "come-around",
                                  f"draw behind {stone_label(i)} to the {_house_zone(*tgt)}", pos, alive)
                    if c:
                        calls.append(c)
    # --- hits ---------------------------------------------------------------------------
    prot = set(protected_guards(pos, alive, shot, hammer))
    for i in range(16):
        if not alive[i] or pos[i, 1] > 30.0:
            continue
        x, y = pos[i]
        mine = i // 8 == team
        guard = is_guard(x, y)
        for w, wname in HIT_WEIGHTS.items():
            if mine and w != W_TAP and not guard:
                continue          # no hard hits on our own stones in the house
            if i in prot and w != W_TAP:
                continue          # cannot remove an opponent free guard (5-rock rule)
            for off in HIT_OFFSETS:
                for cw in (False, True):
                    bx = pt.broom_for_hit(w, cw, pos[i], off)
                    if bx is None or abs(bx) > 7.0:
                        continue
                    rho_s = float(np.hypot(x, y - 126.0))
                    if pt.first_blocker(w, cw, bx, pos, alive, ignore=(i,), until_rho=rho_s - 0.5) >= 0:
                        continue
                    if w == W_TAP:
                        kind = "raise" if mine else "tap"
                        name = (f"raise {stone_label(i)}" if mine else f"tap back {stone_label(i)}")
                    elif guard and w == W_PEEL:
                        # (only our own GUARDS get hard hits, see above: name them as ours, since
                        # "made" for these means our stone is gone)
                        kind = "peel"
                        name = f"clear our guard {stone_label(i)}" if mine else f"peel the guard {stone_label(i)}"
                    else:
                        kind = "hit"
                        name = hit_name(stone_label(i), off, mine) + f" ({wname})"
                    calls.append(Call(kind, name, bx, w, cw, 0, C.default_weight_tolerance(w), SWEEP_NONE,
                                      0.0, (float(x), float(y)), i, {"offset": off}))
    # --- throw it away (useful to keep a blank) -----------------------------------------
    for bx, cw in ((6.6, True), (-6.6, False)):
        if pt.first_blocker(W_PEEL, cw, bx, pos, alive) < 0:
            calls.append(Call("throwaway", "throw it through (keep it clean)", bx, W_PEEL, cw, 0, 1))
            break
    if combos:
        from .combos import combo_calls
        calls += combo_calls(pt, pos, alive, shot, hammer)
    return calls

"""Outcome cloud: where a call's stones finish across many throws at the thrower's skill.

The same execution model the AI plans with (line and weight errors, the sweepers' noisy weight
read) is sampled `n` times. The bridge draws one dot per throw where the shooter came to rest
(green = the call was made, amber = missed) and, for hits, a red dot where the target was left
in play. The panel sums it up: make %, how the misses go (short / long, left / right), what
happens to the target stone.
"""
from __future__ import annotations

import math

import numpy as np

from .rules import delivered_index, in_house
from .search import N_SWEEP_DRAWS, Situation, execute, made
from .shots import Call, stone_label

GREEN, AMBER, RED = "#3fb950", "#f0b429", "#f85149"
COLORS = [GREEN, AMBER, RED]
HIT_KINDS = ("hit", "peel", "tap", "raise", "double", "triple", "runback", "split", "tick")
TAKEOUTS = ("hit", "peel", "double", "triple", "runback")


def _rho(x: float, y: float) -> float:
    return math.hypot(x, y - 126.0)


def sample(pt, sit: Situation, call: Call, n: int = 120, seed: int = 7) -> dict:
    """Throw `call` n times at the thrower's skill. Returns dots ([x, y, colour index]) and counts."""
    params = sit.params()
    skill = sit.skills[sit.team]
    shooter = delivered_index(sit.shot, sit.hammer)
    alive0 = sit.alive.copy()
    alive0[shooter] = False
    z = np.random.default_rng(seed).standard_normal((n, 2 + N_SWEEP_DRAWS))
    dots = []
    c = {"n": n, "made": 0, "out": 0, "short": 0, "long": 0, "left": 0, "right": 0,
         "target_out": 0, "stays": 0, "house": 0}
    T = call.target if call.target else None
    j = call.target_stone
    hit = call.kind in HIT_KINDS and j >= 0
    for k in range(n):
        npos, nalive, _ = execute(pt, params, sit.pos, alive0, sit.shot, sit.hammer, call, skill, z[k])
        ok = bool(made(call, npos, nalive, shooter))
        c["made"] += ok
        if nalive[shooter]:
            x, y = float(npos[shooter, 0]), float(npos[shooter, 1])
            dots.append([round(x, 3), round(y, 3), 0 if ok else 1])
            c["stays"] += 1
            c["house"] += in_house(x, y)
            if T and not hit and not ok:
                dr = _rho(x, y) - _rho(*T)
                if dr > 1.0:
                    c["long"] += 1
                elif dr < -1.0:
                    c["short"] += 1
                if x - T[0] > 1.0:
                    c["right"] += 1
                elif x - T[0] < -1.0:
                    c["left"] += 1
        else:
            c["out"] += 1
        if hit:
            if not nalive[j]:
                c["target_out"] += 1
            elif call.kind in TAKEOUTS:
                dots.append([round(float(npos[j, 0]), 3), round(float(npos[j, 1]), 3), 2])
    return {"dots": dots, "counts": c, "hit": hit, "takeout": hit and call.kind in TAKEOUTS}


def panel(res: dict, call: Call, name: str, skill_text: str) -> dict:
    c = res["counts"]
    n = max(1, c["n"])
    pc = lambda k: f"{100 * c[k] / n:.0f}%"   # noqa: E731
    lines = [f"<b>Makes it {pc('made')}</b> of {n} throws."]
    if res["takeout"]:
        lab = stone_label(call.target_stone)
        lines.append(f"Takes {lab} out {pc('target_out')} · your stone stays in play {pc('stays')}"
                     f" (in the house {pc('house')}).")
    elif res["hit"] and call.kind == "tap":      # made = their stone a foot or more further back, or out
        lines.append(f"{stone_label(call.target_stone)} goes out of play {pc('target_out')} (that counts as made) · "
                     f"your stone stays in play {pc('stays')} (in the house {pc('house')}).")
    elif res["hit"]:
        lines.append(f"Your stone stays in play {pc('stays')} (in the house {pc('house')}).")
    else:
        miss = [f"{pc(k)} {w}" for k, w in (("short", "short"), ("long", "long"), ("left", "left"), ("right", "right"))
                if c[k] > 0]
        if miss:
            lines.append("Misses by more than a foot: " + ", ".join(miss) + ".")
        if c["out"]:
            lines.append(f"Out of play (or hogged) {pc('out')}.")
    red = any(d[2] == 2 for d in res["dots"])
    legend = (f"<color={GREEN}>●</color> made  <color={AMBER}>●</color> missed"
              + (f"  <color={RED}>●</color> their stone left in play" if red else ""))
    lines.append(legend + "   (press X again to hide)")
    return {"title": f"Where it ends up: {n} throws at your skill ({skill_text})",
            "subtitle": f"Your call, read as: <b>{name}</b>", "lines": lines}

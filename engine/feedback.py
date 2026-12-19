"""Broom & weight feedback after one of your throws (M4).

Splits a miss into the call (where a perfect throw of your broom/weight/handle would have
stopped) and the execution (the game's own record of thrown vs attempted broom and distance).
If you marked a target (right-click on the ice) before throwing, it also gives the ideal broom
and weight for that target on this ice.
"""
from __future__ import annotations

import math

import numpy as np

from . import constants as C
from .coach import GAME_WEIGHT_LABELS, broom_words, ft_in, handle_words
from .paths import PathTable
from .physics import Position, throw
from .rules import pin_distance
from .shots import _house_zone, stone_label


def where(p) -> str:
    x, y = float(p[0]), float(p[1])
    if pin_distance(x, y) < 6.46:
        return f"the {_house_zone(x, y)}"
    if 0.46 < y <= 21:
        return "a guard position"
    return "out of the house"


def inches(ft: float) -> str:
    return f"{abs(ft) * 12:.0f}″"


# Seconds in the game's hit-weight labels ("Backline (13.8 sec)" … "Peel (5 s)"), by weight index.
LABEL_SECONDS = {21: 13.8, 22: 13.5, 23: 13.25, 24: 13.0, 25: 12.7, 26: 12.1, 27: 11.5, 28: 11.0,
                 29: 10.5, 30: 10.0, 31: 9.5, 32: 9.0, 33: 8.5, 34: 8.0, 35: 7.5, 36: 7.0, 37: 6.5,
                 38: 6.0, 39: 5.5, 40: 5.0}
HIT_MIN_INDEX = C.DRAW_MAX_INDEX + 2        # "Backline+" and up: the stone isn't meant to stop in play


def weight_words(w: int, att_dist: float, thr_dist: float) -> str:
    """How the weight came out. Draws: feet past/short of where it would have stopped. Hits: the
    game keeps hit weight as a virtual slide distance (hundreds of feet), so say which weight label
    the throw matched instead, in the labels' own seconds."""
    if w < HIT_MIN_INDEX:
        err = thr_dist - att_dist
        return ("right on your weight." if abs(err) < 0.25 else
                f"{abs(err):.1f} ft {'heavy' if err > 0 else 'light'}.")
    idx = float(np.interp(thr_dist, C.DF, np.arange(len(C.DF))))
    if abs(idx - w) < 0.25:
        return "right on your weight."
    ks = sorted(LABEL_SECONDS)
    secs = float(np.interp(idx, ks, [LABEL_SECONDS[k] for k in ks]))
    ds = secs - LABEL_SECONDS[w]
    li = int(round(min(max(idx, 0), len(C.DF) - 1)))
    side, speed = ("heavy" if idx > w else "light"), f"about {abs(ds):.1f} s {'faster' if ds < 0 else 'slower'}"
    if li == w:
        return f"a touch {side} ({speed} than “{GAME_WEIGHT_LABELS[w]}”)."
    return f"{side}: thrown like “{GAME_WEIGHT_LABELS[li]}” instead of “{GAME_WEIGHT_LABELS[w]}” ({speed})."


def refine_broom(params, w: int, cw: bool, target, bx0: float, iters: int = 3):
    """Correct the rotation-trick broom with the exact simulator (empty sheet)."""
    bx = bx0
    p = None
    for _ in range(iters):
        out, _, _ = throw(Position(), 0, bx, C.DF[w], cw, params)
        p = out.pos[0]
        ang_t = math.atan2(target[0], 126.0 - target[1])
        ang_p = math.atan2(p[0], 126.0 - p[1])
        bx = 126.0 * math.tan(math.atan2(bx, 126.0) + (ang_t - ang_p))
    return bx, p


def feedback(pt: PathTable, params: np.ndarray, before: Position, shooter: int, ctrl: dict,
             result: dict, intent=None) -> list[str]:
    att, thr = result["attempted"], result["thrown"]
    w = int(ctrl["weight"])
    cw = ctrl["handle"] == "CW"
    # the attempted broom as the game throws it: on the tee line (the thrown broom already is)
    bx = C.tee_broom(att)
    lines = []
    line_err = float(thr["broom_x"]) - bx
    exec_line = "<b>Your throw</b> went "
    exec_line += ("right on your broom" if abs(line_err) < 1 / 24 else
                  f"{inches(line_err)} {'right' if line_err > 0 else 'left'} of your broom")
    exec_line += " and " + weight_words(w, float(att["distance"]), float(thr["distance"]))
    lines.append(exec_line)
    out, _, _ = throw(before, shooter, bx, float(att["distance"]), cw, params)
    perfect = out.pos[shooter] if out.alive[shooter] else None
    if intent is None:
        lines.append("<b>Your call</b>: a perfect throw would have "
                     + (f"stopped at {where(perfect)}." if perfect is not None else "gone out of play."))
        from .callread import read_call, read_lines
        team = shooter // 8
        try:
            rd = read_call(pt, params, before.pos, before.alive, team, w, cw, bx,
                           shot=result.get("shot"), hammer=result.get("hammer"))
        except Exception:
            rd = None
        if rd is not None:
            from .callread import broom_height_note
            lines += read_lines(rd, pt, before.pos, before.alive, w, cw, bx, after=True)
            note = broom_height_note(att)
            if note:
                lines.append(note)
            lines.append("<i>Not what you meant? Right-click your target before you throw for exact advice.</i>")
            return lines
        if w < HIT_MIN_INDEX:
            rb, _ = refine_broom(params, 15, cw, (0.0, 0.0), pt.broom_for_final(15, cw, (0.0, 0.0)))
            lines.append(f"On this ice a button draw ({handle_words(cw)}, “{GAME_WEIGHT_LABELS[15]}”) "
                         f"needs the {broom_words(rb)}.")
            lines.append("<i>Tip: right-click the ice before you throw to mark your target and get exact advice.</i>")
        else:
            lines.append("<i>Tip: right-click the stone you're hitting before you throw to get the exact broom.</i>")
        return lines
    T = np.asarray(intent, float)
    j, best = -1, 0.8          # a target on a stone means "hit this stone"
    for i in range(16):
        if before.alive[i]:
            d = float(np.hypot(*(before.pos[i] - T)))
            if d < best:
                j, best = i, d
    if w <= C.DRAW_MAX_INDEX and j < 0:
        if perfect is not None:
            d = perfect - T
            parts = []
            if abs(d[0]) >= 0.25:
                parts.append(f"{abs(d[0]):.1f} ft {'right' if d[0] > 0 else 'left'}")
            if abs(d[1]) >= 0.25:
                parts.append(f"{abs(d[1]):.1f} ft {'short' if d[1] > 0 else 'long'}")
            lines.append("<b>Your call</b>: a perfect throw would have stopped "
                         + (" and ".join(parts) + " of your target." if parts else "on your target."))
        iw = pt.draw_weight_for(T, cw, max_short=0.7)
        if iw < 0:
            iw = pt.draw_weight_for(T, cw, max_short=3.0)
        if iw < 0:
            lines.append("That target can't be reached with a draw weight.")
            return lines
        ibx, _ = refine_broom(params, iw, cw, T, pt.broom_for_final(iw, cw, T))
        lines.append(f"<b>Ideal for your target</b>: {broom_words(ibx)}, weight “{GAME_WEIGHT_LABELS[iw]}”, "
                     f"{handle_words(cw)}.")
        db = abs(bx - ibx)
        if db < 1 / 12:
            line_word = "about right"
        else:
            narrow = abs(bx - T[0]) < abs(ibx - T[0])
            line_word = f"{inches(db)} too {'narrow (not enough ice)' if narrow else 'wide (too much ice)'}"
        dw = C.DF[w] - C.DF[iw]
        weight_word = "right" if iw == w else f"{abs(dw):.0f} ft too {'heavy' if dw > 0 else 'light'}"
        lines.append(f"<b>Line</b>: your broom was {line_word}.   <b>Weight</b>: {weight_word}.")
    else:
        if j < 0:
            lines.append("Right-click on a stone to mark a hit.")
            return lines
        ibx = pt.broom_for_hit(w, cw, before.pos[j], 0.0)
        if ibx is None:
            lines.append(f"Your weight can't reach {stone_label(j)}.")
            return lines
        db = bx - ibx
        lines.append(f"<b>To hit {stone_label(j)} on the nose</b> with your weight: {broom_words(ibx)}. "
                     + ("Your broom was right." if abs(db) < 1 / 12 else
                        f"Yours was {inches(db)} {'right' if db > 0 else 'left'} of that."))
    return lines

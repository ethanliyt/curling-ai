"""Read which call your settings are going for, and how your broom and weight compare with it.

Your handle, weight and broom are matched to the nearest standard call (the AI's vocabulary):
- hit weights: the stone your broom lines up on, then nose / roll left / roll right from where
  the broom sits;
- draw weights: where a perfect throw would stop on an empty sheet, snapped to a freeze on a
  stone it would stop against, a tap or raise if the path runs into a house stone well before
  it would stop, a come-around if it stops straight behind a guard, or the centre line when it
  stops within a foot of it. Otherwise the spot itself is taken as the target.
- any weight whose perfect throw does something the simulation scan names (double, triple,
  runback, hit and roll behind cover, raise to a spot, split, tick) is read as that shot, with
  the window of brooms that makes it.
A right-click target replaces the read. The ideal broom and weight come from the same path table
and simulator as the post-throw feedback, so the numbers agree.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import constants as C
from .coach import GAME_WEIGHT_LABELS, broom_words, ft_in, handle_words
from .rules import is_guard, pin_distance
from .shots import _house_zone, cover_spot, hit_name, stone_label

HACK = np.array([0.0, 126.0])
HIT_MIN_INDEX = C.DRAW_MAX_INDEX + 2        # "Backline+" and up: not meant to stop in play
TAP_MAX_INDEX = C.TAP_MAX_INDEX             # "Backline+": taps and raises; "Hack" and up read as hits,
                                            # the way they are graded (server.infer_intent)
PEEL_MIN_INDEX = 32                         # "Peel (9 s)" and up
ROLL = 0.4                                  # hit offset the call library uses for rolls (ft)
HIT_KINDS = ("hit", "peel", "tap", "raise", "double", "triple", "runback", "split", "tick")
MULTI_KINDS = ("double", "triple", "runback")


@dataclass
class Read:
    name: str
    kind: str              # draw | guard | freeze | come-around | tap | raise | hit | peel
    target: tuple          # aimed point (the stone itself for hits)
    stone: int             # target stone, or -1
    broom: float           # broom the call needs with your handle (with your weight, for hits)
    weight: int            # weight the call needs (draw-type calls) or yours (hits)
    exact: bool = False    # from your right-click target rather than a read
    offset: float = 0.0    # hits: 0 nose, +0.4 roll left, -0.4 roll right (paths.broom_for_hit)
    window: object = None  # multi-stone hits: the combos.Window of brooms that make it
    near: object = None    # a double / runback a small broom change away (combos.Window)
    illegal: bool = False  # it would knock out a free guard before stone 6 (5-rock rule), or (a
                           # tick) move a centre-line one off the line (no-tick rule)
    no_tick: bool = False  # a single-stone hit or tap that moves a centre-line free guard off the
                           # line, still in play, before stone 6 (no-tick rule)


def _rho(p) -> float:
    return float(np.hypot(p[0] - HACK[0], p[1] - HACK[1]))


def _draw_ideal(pt, params, target, cw: bool):
    """(weight, broom) that stops a perfect throw on `target` (weight at or just short of it)."""
    from .feedback import refine_broom          # feedback imports this module
    w = pt.draw_weight_for(target, cw, max_short=0.7)
    if w < 0:
        w = pt.draw_weight_for(target, cw, max_short=3.0)
    if w < 0:
        return None
    return w, refine_broom(params, w, cw, target, pt.broom_for_final(w, cw, target))[0]


def _hit_read(pt, pos, team: int, i: int, w: int, cw: bool, bx: float, exact: bool = False,
              nose_only: bool = False) -> Read | None:
    s = pos[i]
    opts = [(0.0, pt.broom_for_hit(w, cw, s, 0.0))]
    if not nose_only and w > TAP_MAX_INDEX:
        opts += [(o, pt.broom_for_hit(w, cw, s, o)) for o in (ROLL, -ROLL)]
    opts = [(o, b) for o, b in opts if b is not None]
    if not opts:
        return None
    off, b = min(opts, key=lambda ob: abs(bx - ob[1]))
    lab = stone_label(i)
    mine = i // 8 == team
    if w <= TAP_MAX_INDEX:
        kind, name = ("raise", f"raise our {lab}") if mine else ("tap", f"tap back their {lab}")
    elif is_guard(float(s[0]), float(s[1])) and w >= PEEL_MIN_INDEX:
        kind, name = "peel", (f"clear our guard {lab}" if mine else f"peel the guard {lab}")
    else:
        kind, name = "hit", hit_name(lab, off, mine)     # the roll is named by where the shooter goes
    return Read(name, kind, (float(s[0]), float(s[1])), i, float(b), w, exact, off)


def _rule_check(rd: Read | None, params, pos, alive, shot, hammer, w: int, cw: bool) -> Read | None:
    """Flag a single-stone hit, peel, tap or raise whose perfect throw breaks a free-guard rule
    before the 6th stone, the way the search plays it out (search.execute): a free guard knocked
    out of play (5-rock: the game puts every stone back and removes the shooter, rules.apply_r6),
    or one touching the centre line moved off it (no-tick: they may have everything put back)."""
    if rd is None or shot is None or hammer is None or not math.isfinite(rd.broom):
        return rd
    from .physics import Position, throw
    from .rules import delivered_index, protected_guards, r7_violation
    prot = protected_guards(pos, alive, shot, hammer)
    if not prot:
        return rd
    shooter = delivered_index(shot, hammer)
    before = Position()
    before.pos[:] = pos
    before.alive[:] = alive
    before.alive[shooter] = False
    out, _, _ = throw(before, shooter, rd.broom, C.DF[w], cw, params)
    rd.illegal = any(not out.alive[i] for i in prot)
    rd.no_tick = not rd.illegal and r7_violation(before.pos, before.alive, out.pos, out.alive, shot, hammer)
    return rd


def read_call(pt, params, pos, alive, team: int, w: int, cw: bool, bx: float, intent=None,
              shot: int | None = None, hammer: int | None = None) -> Read | None:
    """The call your settings are going for (None when they don't match anything sensible).
    With shot and hammer it also recognises doubles, triples, runbacks and raise takeouts."""
    pos = np.asarray(pos, float)
    alive = np.asarray(alive, bool)
    live = [i for i in range(16) if alive[i]]
    if intent is None and shot is not None and w >= HIT_MIN_INDEX:
        rd = _multi_read(pt, params, pos, alive, shot, hammer, w, cw, bx)
        if rd is not None:
            return rd
    if intent is not None:
        T = np.asarray(intent, float)
        near = sorted((float(np.hypot(*(pos[i] - T))), i) for i in live)
        if near and near[0][0] < 0.8:            # a target on a stone means "hit this stone"
            return _rule_check(_hit_read(pt, pos, team, near[0][1], w, cw, bx, exact=True, nose_only=True),
                              params, pos, alive, shot, hammer, w, cw)
        ideal = _draw_ideal(pt, params, T, cw)
        name = (f"draw to the {_house_zone(*T)}" if pin_distance(*T) < 6.5 else
                "guard on your spot" if is_guard(*T) else "your marked spot")
        if ideal is None:
            return Read(name, "draw", (float(T[0]), float(T[1])), -1, math.nan, -1, True)
        return Read(name, "draw", (float(T[0]), float(T[1])), -1, ideal[1], ideal[0], True)

    if w >= HIT_MIN_INDEX:
        best = None
        for i in live:
            b0 = pt.broom_for_hit(w, cw, pos[i], 0.0)
            if b0 is not None and (best is None or abs(bx - b0) < best[0]):
                best = (abs(bx - b0), i)
        if best is None or best[0] > 1.0:          # not within a stone of any nose hit
            return None
        rd = _rule_check(_hit_read(pt, pos, team, best[1], w, cw, bx), params, pos, alive, shot, hammer, w, cw)
        if rd is not None and shot is not None:
            from .combos import nearby
            rd.near = nearby(pt, params, pos, alive, shot, hammer, w, cw, bx)
        return rd

    P, stopped = pt.final_position(w, cw, bx)
    if not stopped:
        return None
    P = np.asarray(P, float)
    rp = _rho(P)
    # a perfect throw runs into a stone well before it would stop: if that makes a raise, split or
    # tick, it beats a freeze / hide read whose own ideal path is blocked anyway
    j = pt.first_blocker(w, cw, bx, pos, alive)
    light = None
    if j >= 0 and rp > _rho(pos[j]) + 0.5 and shot is not None:
        light = _multi_read(pt, params, pos, alive, shot, hammer, w, cw, bx)

    def prefer(rd: Read) -> Read:
        if light is not None:
            ign = (rd.stone,) if rd.stone >= 0 else ()
            if pt.first_blocker(rd.weight, cw, rd.broom, pos, alive, ignore=ign,
                                until_rho=_rho(rd.target) - 0.6) >= 0:
                return light
        return rd

    # freeze: it would stop against a stone in or near the house
    best = None
    for i in live:
        x, y = pos[i]
        if y < 8.0 and pin_distance(x, y) < 7.5:
            d = HACK - pos[i]
            spot = pos[i] + 0.95 * d / np.hypot(*d)
            dist = float(np.hypot(*(P - spot)))
            if dist < 1.5 and (best is None or dist < best[0]):
                best = (dist, i, spot)
    if best is not None:
        _, i, spot = best
        ideal = _draw_ideal(pt, params, spot, cw)
        if ideal is not None:
            who = "our" if i // 8 == team else "their"
            return prefer(Read(f"freeze to {who} {stone_label(i)}", "freeze", (float(spot[0]), float(spot[1])),
                               i, ideal[1], ideal[0]))
    # hiding: it would stop straight behind a stone (as seen from the hack): a guard (come-around)
    # or a stone in the house (draw behind it). Checked before taps, so a draw meant to curl in
    # behind a stone that clips it on the way is still read as that, with a warning.
    best = None
    for g in live:
        gx, gy = pos[g]
        if _rho(pos[g]) > rp - 1.5 or not (is_guard(gx, gy) or pin_distance(gx, gy) < 7.0):
            continue
        behind = HACK + (pos[g] - HACK) / np.hypot(*(pos[g] - HACK)) * rp
        dist = float(np.hypot(*(P - behind)))
        if dist < 1.2 and pin_distance(*behind) < 6.5 and (best is None or dist < best[0]):
            best = (dist, g, behind)
    if best is not None:
        _, g, behind = best
        ideal = _draw_ideal(pt, params, behind, cw)
        if ideal is not None:
            gx, gy = pos[g]
            nm = (f"come around {stone_label(g)} to the {_house_zone(*behind)}" if is_guard(gx, gy) else
                  f"draw behind {stone_label(g)} to the {_house_zone(*behind)}")
            return prefer(Read(nm, "come-around", (float(behind[0]), float(behind[1])), -1, ideal[1], ideal[0]))
    # tap / raise: the path runs into a stone well before it would stop. A stone in the house
    # counts whatever the contact; a guard only when the broom is lined up on its nose (a raise
    # or tap of the guard), since a glancing touch on a guard is a draw that's blocked.
    if light is not None:
        return light
    if j >= 0 and rp > _rho(pos[j]) + 0.5:
        nose = pt.broom_for_hit(w, cw, pos[j], 0.0)
        if pin_distance(*pos[j]) < 6.5 or (nose is not None and abs(bx - nose) < 0.35):
            r = _hit_read(pt, pos, team, j, w, cw, bx, nose_only=True)
            if r is not None:
                return _rule_check(r, params, pos, alive, shot, hammer, w, cw)
    # cover: a guard that stops on the line from the hack to one of our stones in the house guards
    # that stone (checked before the centre-line snap, which would pull it off the stone's line)
    if is_guard(*P):
        best = None
        for s in live:
            sx, sy = pos[s]
            if s // 8 != team or sy > 6.0 or pin_distance(sx, sy) > 6.5 or _rho(pos[s]) < rp + 2.0:
                continue
            spot = np.asarray(cover_spot((sx, sy), float(P[1])))
            dist = abs(float(P[0] - spot[0]))
            if dist < 0.9 and (best is None or dist < best[0]):
                best = (dist, s, spot)
        if best is not None:
            _, s, spot = best
            ideal = _draw_ideal(pt, params, spot, cw)
            if ideal is not None:
                return prefer(Read(f"guard our {stone_label(s)}", "guard", (float(spot[0]), float(spot[1])), s,
                                   ideal[1], ideal[0]))
    # open draw or guard: the centre line if it stops within a foot of it, else the spot itself
    if pin_distance(*P) < 6.5 or is_guard(*P):
        T = np.array([0.0, P[1]]) if abs(P[0]) < 1.0 else P
        ideal = _draw_ideal(pt, params, T, cw)
        if ideal is None:
            return None
        if is_guard(*T):
            kind = "guard"
            name = "centre guard" if abs(T[0]) < 0.8 else f"corner guard ({'left' if T[0] < 0 else 'right'})"
        else:
            kind, name = "draw", f"draw to the {_house_zone(*T)}"
        return Read(name, kind, (float(T[0]), float(T[1])), -1, ideal[1], ideal[0])
    return None


def _multi_read(pt, params, pos, alive, shot, hammer, w, cw, bx) -> Read | None:
    """Your exact settings, thrown perfectly, make a shot the simulation scan names: two or more
    stones out, a runback, a hit and roll behind cover, or (light weights) a raise, split or tick."""
    from .combos import call_kind, name, outcome, window_at
    from .rules import protected_guards
    res = outcome(pt, params, pos, alive, shot, hammer, w, cw, bx)
    if not res.kind:
        return None
    win = window_at(pt, params, pos, alive, shot, hammer, w, cw, bx, res)
    centre = win.centre if win is not None else bx
    tgt = (float(pos[res.first, 0]), float(pos[res.first, 1])) if res.first >= 0 else (0.0, 0.0)
    prot = set(protected_guards(pos, alive, shot, hammer))
    if res.kind == "tick":       # no-tick rule: a centre-line free guard moved off the line
        illegal = res.first in prot and abs(tgt[0]) <= C.CENTRE_LINE_TOUCH
    else:
        illegal = bool(set(res.out) & prot)
    return Read(name(res), call_kind(res), tgt, res.first, centre, w, window=win, illegal=illegal)


def _rule_warning(rd: Read) -> str | None:
    """The 5-rock / no-tick warning for a read that breaks one of them (None when it is legal)."""
    if not (rd.illegal or rd.no_tick):
        return None
    if rd.kind == "tick" or rd.no_tick:
        return ("<color=#f0883e><b>Heads up:</b></color> that moves a centre-line guard off the centre line "
                "before the 6th stone: under the no-tick rule they can have everything put back.")
    return ("<color=#f0883e><b>Heads up:</b></color> that knocks out a free guard before the 6th stone: "
            "the 5-rock rule puts everything back and removes your stone.")


def _amount(d: float) -> str:
    return f"{abs(d) * 12:.0f}″" if abs(d) < 1.0 else ft_in(d)


def _where(x: float) -> str:
    return broom_words(x).removeprefix("broom ")


def broom_height_note(ctrl: dict | None) -> str | None:
    """A note for a broom set up or down the sheet (a click on the ice, which keeps its height when
    the broom is then moved with the controls): the game throws along the line from the hack
    through the broom, and every broom the coach names is where a line crosses the TEE line, so
    the number in the game's broom box is not the one to compare. None when they agree."""
    if not ctrl:
        return None
    try:
        x, y = float(ctrl["broom_x"]), float(ctrl.get("broom_y") or 0.0)
    except (KeyError, TypeError, ValueError):
        return None
    tee = C.tee_broom_x(x, y)
    if abs(tee - x) < 1 / 24:           # under half an inch apart
        return None
    return (f"<i>Your broom sits {abs(y):.0f} ft {'in front of' if y > 0 else 'behind'} the tee line, so it is "
            f"thrown on {_where(tee)} at the tee line. The brooms named here are tee-line positions.</i>")


def read_lines(rd: Read, pt, pos, alive, w: int, cw: bool, bx: float, after: bool = False) -> list[str]:
    """Plain-language comparison of your broom and weight with the call `rd`. `after` = past tense
    (post-throw feedback) instead of instructions before you throw."""
    hit = rd.kind in HIT_KINDS
    head = f"<b>{'Your target' if rd.exact else 'Read as'}:</b> {rd.name} ({handle_words(cw)}"
    head += f", your “{GAME_WEIGHT_LABELS[w]}”)." if hit else ")."
    out = [head]
    if not math.isfinite(rd.broom):
        out.append("That spot can't be reached with a draw weight.")
        return out
    if rd.window is not None or rd.kind in MULTI_KINDS:
        return out + _multi_lines(rd, pt, w, cw, bx, after)
    tx = rd.target[0]
    db = bx - rd.broom
    if abs(db) < 1 / 12:
        out.append(f"<b>Broom:</b> right on ({_where(rd.broom)}).")
    else:
        narrow = abs(bx - tx) < abs(rd.broom - tx)
        out.append(f"<b>Broom:</b> {_amount(db)} too {'narrow (not enough ice)' if narrow else 'wide (too much ice)'}: "
                   f"{'it needed' if after else 'set it to'} {_where(rd.broom)}.")
    if rd.kind in ("hit", "peel"):
        alt = w + 2 if w + 2 < len(C.DF) else w - 2
        b_alt = pt.broom_for_hit(alt, cw, rd.target, rd.offset)
        txt = f"<b>Weight:</b> that broom is for your “{GAME_WEIGHT_LABELS[w]}”"
        if b_alt is not None and abs(b_alt - rd.broom) >= 1 / 24:
            narrower = abs(b_alt - tx) < abs(rd.broom - tx)
            txt += (f"; at “{GAME_WEIGHT_LABELS[alt]}” it would be {_amount(b_alt - rd.broom)} "
                    f"{'narrower' if narrower else 'wider'}")
        out.append(txt + ".")
    elif hit:
        out.append(f"<b>Weight:</b> that broom is for your “{GAME_WEIGHT_LABELS[w]}”.")
    elif rd.weight == w:
        out.append("<b>Weight:</b> right.")
    else:
        dw = C.DF[w] - C.DF[rd.weight]
        out.append(f"<b>Weight:</b> {abs(dw):.0f} ft too {'heavy' if dw > 0 else 'light'}: "
                   f"{'it needed' if after else 'use'} “{GAME_WEIGHT_LABELS[rd.weight]}”.")
    if rd.illegal or rd.no_tick:    # a plain hit, peel or tap on a free guard (multi-stone reads: _multi_lines)
        out.append(_rule_warning(rd))
    # is the way in clear, for your broom and for the ideal one?
    ign = (rd.stone,) if rd.stone >= 0 else ()
    until = _rho(rd.target) - (0.5 if hit else 0.6)
    w_ideal = w if hit else rd.weight
    j_ideal = pt.first_blocker(w_ideal, cw, rd.broom, pos, alive, ignore=ign, until_rho=until)
    j_user = pt.first_blocker(w, cw, bx, pos, alive, ignore=ign, until_rho=until)
    warn = "<color=#f0883e><b>Heads up:</b></color> "
    if j_ideal >= 0:
        out.append(warn + f"even a perfect throw of this call runs into {stone_label(j_ideal)} on the way: "
                          "try the other turn or another call.")
    elif j_user >= 0:
        out.append(warn + f"your broom {'took' if after else 'takes'} it into {stone_label(j_user)} on the way; "
                          "with the right broom the path is clear.")
    if rd.near is not None:
        from .combos import name as combo_name
        d = rd.near.centre - bx
        out.append(f"<b>Nearby:</b> {combo_name(rd.near.res)}: the broom {_amount(d)} further "
                   f"{'right' if d > 0 else 'left'} ({_where(rd.near.centre)}), a {_amount(rd.near.width)} window.")
    if not rd.exact and not after:
        out.append("<i>Not what you meant? Right-click your target on the ice, then press L again.</i>")
    return out


def _multi_lines(rd: Read, pt, w: int, cw: bool, bx: float, after: bool) -> list[str]:
    win = rd.window
    out = []
    if win is None:
        out.append("<b>Broom:</b> that's a very thin window: a hair either way and it's a different shot.")
    else:
        span = f"{_where(win.lo)} to {_where(win.hi)}, a {_amount(win.width)} window"
        off = bx - win.centre
        if abs(off) < 1 / 24:
            out.append(f"<b>Broom:</b> right in the middle of the window ({span}).")
        else:
            out.append(f"<b>Broom:</b> inside the window ({span}), {_amount(off)} off its middle: "
                       f"{'the middle was' if after else 'set it to'} {_where(win.centre)} for the most room.")
    if rd.illegal:
        out.append(_rule_warning(rd))
    out.append(f"<b>Weight:</b> that window is for your \u201c{GAME_WEIGHT_LABELS[w]}\u201d.")
    return out

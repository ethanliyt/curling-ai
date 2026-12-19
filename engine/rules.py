"""Rules of Chess On Ice 4.2 (+ the World Curling no-tick rule the game lacks). SPEC §1, §6, §8.

Stone index = team*8 + number. Shot index s (0..15) is thrown by the hammer team when s is odd;
the delivered stone is number s // 2 of the throwing team.
"""
from __future__ import annotations

import math

import numpy as np

from . import constants as C

Z2 = C.ROCK_Z * C.ROCK_Z


def pin_distance(x: float, y: float) -> float:
    return math.sqrt(x * x + y * y + Z2)


def in_play(x: float, y: float) -> bool:
    return y <= 120.0 and -6.54 < x < 6.54 and y > -6.46


def in_house(x: float, y: float) -> bool:
    return pin_distance(x, y) < C.HOUSE_EDGE


def is_guard(x: float, y: float) -> bool:
    """Rock.IsGuard: past the near hog, between sidelines, fully above the tee line, not in house."""
    return y <= 93.0 and -6.54 < x < 6.54 and y > 0.46 and not in_house(x, y)


def thrower(shot: int, hammer: int) -> int:
    return hammer if shot % 2 == 1 else 1 - hammer


def delivered_index(shot: int, hammer: int) -> int:
    return thrower(shot, hammer) * 8 + shot // 2


def score_end(pos: np.ndarray, alive: np.ndarray) -> tuple[int, int]:
    """(team, points) for a finished end; (-1, 0) for a blank. Game.CalculateScoreForEnd."""
    best = [math.inf, math.inf]
    dists: list[list[float]] = [[], []]
    for i in range(16):
        if not alive[i]:
            continue
        d = pin_distance(pos[i, 0], pos[i, 1])
        t = i // 8
        dists[t].append(d)
        best[t] = min(best[t], d)
    for t in (0, 1):
        n = sum(1 for d in dists[t] if d < best[1 - t] and d <= C.HOUSE_EDGE)
        if n > 0:
            return t, n
    return -1, 0


def signed_score(pos: np.ndarray, alive: np.ndarray, team: int) -> int:
    """End score from `team`'s perspective (+ for team, - for opponent)."""
    t, n = score_end(pos, alive)
    return 0 if t < 0 else (n if t == team else -n)


# ---- free guard zone (R6, implemented by the game) and no-tick (R7, enforced by the bridge) --

def protected_guards(pos: np.ndarray, alive: np.ndarray, shot: int, hammer: int) -> list[int]:
    """Opponent rocks #0/#1 that are free guards for this shot (Game.SetFreeGuards)."""
    if shot >= 5:
        return []
    opp = 1 - thrower(shot, hammer)
    out = []
    for n in (0, 1):
        i = opp * 8 + n
        if alive[i] and is_guard(pos[i, 0], pos[i, 1]):
            out.append(i)
    return out


def apply_r6(before_pos, before_alive, after_pos, after_alive, shot: int, hammer: int):
    """Returns (pos, alive, violated). On violation all stones go back and the delivered stone
    is removed (Game.HandleFreeGuardZoneViolations)."""
    prot = protected_guards(before_pos, before_alive, shot, hammer)
    if any(not after_alive[i] for i in prot):
        pos = before_pos.copy()
        alive = before_alive.copy()
        alive[delivered_index(shot, hammer)] = False
        return pos, alive, True
    return after_pos, after_alive, False


def r7_violation(before_pos, before_alive, after_pos, after_alive, shot: int, hammer: int) -> bool:
    """No-tick: an opponent free guard touching the centre line was moved off it (still in play)."""
    for i in protected_guards(before_pos, before_alive, shot, hammer):
        if abs(before_pos[i, 0]) <= C.CENTRE_LINE_TOUCH and after_alive[i] \
                and abs(after_pos[i, 0]) > C.CENTRE_LINE_TOUCH:
            return True
    return False


def r7_restore(before_pos, before_alive, shot: int, hammer: int):
    pos = before_pos.copy()
    alive = before_alive.copy()
    alive[delivered_index(shot, hammer)] = False
    return pos, alive

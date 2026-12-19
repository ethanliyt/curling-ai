"""Replay logged game shots through the physics replica (M2 calibration / validation).

A bridge log (data/games/*.jsonl) contains, per shot, the thrown broom x, thrown distance,
handle, and the final position of all 16 stones. Replaying = simulate the thrown inputs from
the previous shot's final position and compare with the logged final position.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .physics import Ice, Position, make_params, throw


@dataclass
class LoggedShot:
    game: str
    end: int
    shot: int
    team: int
    shooter: int
    broom_x: float
    distance: float
    cw: bool
    before: Position
    after: Position
    ice: Ice
    sweep_strength: tuple = (14.0, 14.0)
    extra: dict = field(default_factory=dict)


def load_log(path: Path) -> list[LoggedShot]:
    msgs = [json.loads(l)["msg"] for l in path.read_text().splitlines() if l.strip()]
    ice = None
    k_game = None
    by_end: dict[int, dict[int, dict]] = {}
    for m in msgs:
        if m.get("type") in ("state", "turn") and ice is None and m.get("state", {}).get("started"):
            st = m["state"]
            ice = Ice.from_state(st["ice"])
            k_game = st.get("k")
        if m.get("type") == "shot_result":
            by_end.setdefault(m["end"], {})[m["shot"]] = m
    if ice is None:
        raise ValueError(f"{path}: no state with ice settings")
    shots: list[LoggedShot] = []
    for end, d in sorted(by_end.items()):
        prev = Position()   # empty sheet at the start of an end
        for s in range(16):
            if s not in d:
                break
            m = d[s]
            after = Position.from_final(m["final"])
            th = m["thrown"]
            if th.get("spin", True):   # skip stones placed by scenario import
                shots.append(LoggedShot(path.name, end, s, m["team"], m["team"] * 8 + s // 2,
                                        th["broom_x"], th["distance"], bool(th["cw"]),
                                        prev, after, ice, extra={"k_game": k_game}))
            prev = after
    return shots


def replay(shot: LoggedShot, coll: dict | None = None):
    """Returns (max stone error ft, per-stone errors, collided?, sim Position)."""
    p = make_params(shot.ice, shot.sweep_strength, coll)
    sim, steps, hit = throw(shot.before, shot.shooter, shot.broom_x, shot.distance, shot.cw, p)
    errs = np.zeros(16)
    for i in range(16):
        a_sim, a_log = sim.alive[i], shot.after.alive[i]
        if a_sim and a_log:
            errs[i] = float(np.hypot(*(sim.pos[i] - shot.after.pos[i])))
        elif a_sim != a_log:
            errs[i] = np.inf      # one says removed, the other in play
    collided = bool(hit.any())
    return float(errs.max()), errs, collided, sim

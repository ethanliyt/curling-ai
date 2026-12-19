"""Strategy check: the AI's call in each classic drill position, for one set of models.

  .venv/bin/python tools/strategy_check.py models [--skill 3,3,3] [--opp 3,3,3] [--out data/strategy_models.json]

Run it for two model folders and diff the outputs to see where the calls change.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.drills import CLASSICS, latest_settings, you  # noqa: E402
from engine.noise import Skill  # noqa: E402
from engine.physics import Ice  # noqa: E402
from engine.search import Searcher, Situation  # noqa: E402


def situation(d: dict, mine: Skill, opp: Skill, ice: Ice) -> Situation:
    pos = np.zeros((16, 2))
    pos[:, 1] = 200.0
    alive = np.zeros(16, dtype=bool)
    for k, (x, y) in d["stones"].items():
        pos[int(k)] = (x, y)
        alive[int(k)] = True
    skills = (mine, opp) if you(d) == 0 else (opp, mine)
    return Situation(pos, alive, d["shot"], 1, d["end"], tuple(d["score"]), skills, ice)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("models")
    ap.add_argument("--skill", default="3,3,3")
    ap.add_argument("--opp", default="3,3,3")
    ap.add_argument("--think", type=float, default=8.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    mine = Skill(*(int(v) for v in a.skill.split(",")))
    opp = Skill(*(int(v) for v in a.opp.split(",")))
    ice = Ice(*latest_settings()[1])
    s = Searcher(models_dir=a.models)
    out = {}
    try:
        for d in CLASSICS:
            ranked = s.choose(situation(d, mine, opp, ice), budget_s=a.think, top=3)
            out[d["id"]] = [{"name": r.call.name, "wp": round(r.wp, 4), "make": round(r.make, 3)} for r in ranked[:3]]
            b = ranked[0]
            print(f"{d['id']} {d['title'][:40]:40s} -> {b.call.name:52s} win {b.wp:.3f} make {b.make:.2f}", flush=True)
    finally:
        s.close()
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

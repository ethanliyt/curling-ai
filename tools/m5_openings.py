"""M5 check: compare opening calls of the v1 AI (rollouts) and the learned models.

  .venv/bin/python tools/m5_openings.py data/m5_models
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.noise import Skill  # noqa: E402
from engine.physics import Ice, Position  # noqa: E402
from engine.search import Searcher, Situation  # noqa: E402

ICE = Ice(20, 25, 37, 0)   # the settings of the user's game: 5 ft curl, 14.5 s hog-to-hog


def sit(stones: dict, shot: int, hammer: int = 1, end: int = 0, score=(0, 0), skill: int = 4) -> Situation:
    p = Position()
    for i, (x, y) in stones.items():
        p.pos[i] = (x, y)
        p.alive[i] = True
    sk = Skill(skill, skill, skill)
    return Situation(p.pos, p.alive, shot, hammer, end, score, (sk, sk), ICE)


# team 1 has the hammer -> team 0 throws shots 0, 2, 4 ...; stone index = team*8 + number
CASES = [
    ("1st stone, no hammer, tied end 1", {}, 0, {}),
    ("2nd stone (hammer) vs their centre guard", {0: (0.0, 12.0)}, 1, {}),
    ("3rd stone (no hammer): own centre guard, their corner guard", {0: (0.0, 12.0), 8: (3.0, 13.0)}, 2, {}),
    ("1st stone, no hammer, leading by 3 in end 7", {}, 0, {"end": 6, "score": (3, 0)}),
    ("1st stone, no hammer, trailing by 2 in end 7", {}, 0, {"end": 6, "score": (0, 2)}),
]


def main() -> int:
    models = sys.argv[1] if len(sys.argv) > 1 else "data/m5_models"
    for skill in (4, 6):
        print(f"\n=== skill level {skill} (both teams) ===")
        for name, stones, shot, kw in CASES:
            s = sit(stones, shot, skill=skill, **kw)
            row = [name]
            for label, md in (("v1", "/nonexistent"), ("v2", models)):
                srch = Searcher(models_dir=md)
                r = srch.choose(s, budget_s=8, top=3)
                srch.close()
                row.append(f"{label}: " + "; ".join(f"{x.call.name} {x.wp:.2f}" for x in r[:2]))
            print(" | ".join(row), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

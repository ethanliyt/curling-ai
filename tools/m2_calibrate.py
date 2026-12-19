"""M2: fit the replica's collision parameters to logged game shots and report accuracy.

  .venv/bin/python tools/m2_calibrate.py [glob ...]   (default: data/games/*.jsonl)

Free flight is an exact port; only the PhysX collision response is modelled. This fits
(e, mu, contact distance, speculative bounce) on shots where exactly one stone was struck,
then reports errors on all collision shots.
"""
from __future__ import annotations

import glob
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.replay import load_log, replay  # noqa: E402


def moved_stones(shot) -> int:
    n = 0
    for i in range(16):
        if i == shot.shooter:
            continue
        b, a = shot.before, shot.after
        if b.alive[i] and (not a.alive[i] or np.hypot(*(a.pos[i] - b.pos[i])) > 0.005):
            n += 1
    return n


def score(shots, coll):
    """Lower is better: (-fraction within 3 in, median error). Robust to the few shots whose
    post-hit speed cut flips on sub-millimetre timing (see docs/CALIBRATION.md)."""
    errs = []
    for s in shots:
        e, _, _, _ = replay(s, coll)
        errs.append(min(e, 3.0))   # removed-vs-in-play mismatch counts as 3 ft
    errs = np.array(errs)
    return (-float(np.mean(errs <= 0.25)), float(np.median(errs))), errs


def summary(errs) -> str:
    return (f"n={len(errs)} median={np.median(errs):.3f} p75={np.percentile(errs, 75):.3f} "
            f"p90={np.percentile(errs, 90):.3f} within3in={np.mean(errs <= 0.25):.0%}")


def main() -> int:
    pats = sys.argv[1:] or ["data/games/*.jsonl"]
    files = sorted({f for p in pats for f in glob.glob(p)})
    shots = [s for f in files for s in load_log(Path(f))]
    singles = [s for s in shots if moved_stones(s) == 1]
    multi = [s for s in shots if moved_stones(s) >= 2]
    print(f"{len(shots)} shots from {len(files)} logs: {len(singles)} single-collision, {len(multi)} multi")

    base = {"e": 0.97, "mu": 0.15, "contact": 0.02, "spec_bounce": 1.0}
    best = (score(singles, base)[0], base)
    print("baseline:", summary(score(singles, base)[1]))
    grid = itertools.product([0.94, 0.97, 1.0], [0.10, 0.15, 0.20],
                             [0.015, 0.02, 0.025], [1.0])
    for e, mu, c, sb in grid:
        coll = {"e": e, "mu": mu, "contact": c, "spec_bounce": sb}
        loss, errs = score(singles, coll)
        if loss < best[0]:
            best = (loss, coll)
            print(f"  better {coll}: {summary(errs)}")
    coll = best[1]
    print("best:", coll)
    print("single collisions:", summary(score(singles, coll)[1]))
    print("multi collisions: ", summary(score(multi, coll)[1]))
    out = Path(__file__).resolve().parents[1] / "engine" / "collision_params.json"
    out.write_text(json.dumps(coll, indent=1))
    print("saved", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

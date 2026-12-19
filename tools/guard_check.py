"""Do the value models undervalue guards at your skill?

For early-end spots where elite teams usually guard, compare each call's one-shot value (what the AI
decides on: the value model scores the position right after the throw) with a deeper value: the call
is thrown, the AI then plays both sides for the next DEPTH-1 stones, and the value model scores the
position after those. A guard's worth is what the next stones do with it, which the one-shot value has
to guess; if guards gain against the AI's own call when looked at deeper, the one-shot values
undervalue them. Every call is thrown on the same random draws (common random numbers), so the
differences between calls are much less noisy than the values themselves.

  .venv/bin/python tools/guard_check.py [--trajectories 48] [--depth 4] [--skill 6,6,6] [--workers 6]
  .venv/bin/python tools/guard_check.py --depth 1          # one-shot values only (a minute)
  .venv/bin/python tools/guard_check.py --classics --depth 0   # classic drills: guard your shot stone,
                                                           # come around your guard, stack the centre
  (--depth 0: play to the end of the end from stone 12 on, scored exactly; 4 stones before that)

Writes data/guard_check.json. Pauses while the Mac is on battery (engine/power.py).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.drills import latest_settings  # noqa: E402
from engine.noise import Skill  # noqa: E402
from engine.physics import Ice  # noqa: E402
from engine.power import wait_for_ac  # noqa: E402
from engine.rules import signed_score, thrower  # noqa: E402
from engine.search import (N_SWEEP_DRAWS, Searcher, Situation, _position_value, _worker_models,  # noqa: E402
                           execute)
from engine.shots import generate  # noqa: E402
from engine.wp import KMAX  # noqa: E402

# Team 1 (Blue) holds the hammer; team 0 throws stone 1. Stone index = team * 8 + number; y is feet in
# front of the far button (the house is 6 ft across from its centre, the far hog line 21 ft out).
GUARDS = ["centre guard", "corner guard"]
SPOTS = [  # label, shot index, stones, end index, score (team 0, team 1), note, the textbook calls to compare
    ("Stone 1, no hammer, tied 0-0, end 1", 0, {}, 0, (0, 0), "elite: centre guard 75-100%", GUARDS),
    ("Stone 1, no hammer, tied 3-3, end 5", 0, {}, 4, (3, 3), "elite: centre guard", GUARDS),
    ("Stone 1, no hammer, up 1, two ends left", 0, {}, 6, (2, 1), "elite: guard 76-84%", GUARDS),
    ("Stone 2, hammer, tied, end 1, facing a centre guard", 1, {0: (0.0, 13.5)}, 0, (0, 0),
     "elite: draw ~60%, corner guard 16-24%", GUARDS),
    ("Stone 2, hammer, tied, end 1, facing a stone at the top of the house", 1, {0: (0.0, 5.0)}, 0, (0, 0),
     "elite: corner guard or draw", GUARDS),
    ("Stone 2, hammer, down 2, three ends left, facing a centre guard", 1, {0: (0.0, 13.5)}, 5, (2, 0),
     "elite: guard 72-91%", GUARDS),
]
CLASSIC_SPOTS = {  # classic drills (engine/drills.py) and the textbook call for each
    "c23": (["centre guard"], "textbook: guard your shot stone"),
    "c20": (["come around"], "textbook: come around your own centre guard"),
    "c11": (["centre guard"], "textbook: stack a second centre guard"),
    "c03": (["centre guard", "come around"], "textbook: build the centre"),
}


def shotrock_spots(n: int, seed: int = 3) -> list:
    """Random late-end spots (stones 11-15) where the team to throw sits shot with an open stone near
    the button and 1-3 of theirs further out; the textbook call is to guard it (a cover guard)."""
    from engine.shots import cover_spot, stone_label
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        shot = int(rng.integers(10, 15))
        team = thrower(shot, 1)
        opp = 1 - team
        r, a = rng.uniform(0.0, 2.0), rng.uniform(0.0, 2 * np.pi)
        stones = {team * 8: (r * np.sin(a), r * np.cos(a))}
        for k in range(int(rng.integers(1, 4))):            # theirs, further from the button than ours
            for _ in range(100):
                rr, aa = rng.uniform(r + 1.0, 5.8), rng.uniform(0.0, 2 * np.pi)
                q = (rr * np.sin(aa), rr * np.cos(aa))
                if all(math.hypot(q[0] - v[0], q[1] - v[1]) > 1.0 for v in stones.values()):
                    stones[opp * 8 + k] = q
                    break
        if rng.random() < 0.5:                              # sometimes a corner guard of theirs
            stones[opp * 8 + 4] = (float(rng.choice([-1, 1]) * rng.uniform(2.2, 3.5)), float(rng.uniform(9.0, 14.0)))
        sx, sy = stones[team * 8]
        cover = cover_spot((sx, sy), 10.0)
        if any(abs(v[0] - cover_spot((sx, sy), v[1])[0]) < 0.9 and v[1] > sy + 1.0
               for k, v in stones.items() if k != team * 8):
            continue                                        # something already in front of it: not open
        end = int(rng.integers(2, 7))
        lead = int(rng.integers(-1, 2))                     # the thrower's lead
        score = (3 + lead, 3) if team == 0 else (3, 3 + lead)
        label = (f"s{len(out) + 1}: stone {shot + 1}, {'hammer' if team == 1 else 'no hammer'}, "
                 f"{'up 1' if lead > 0 else 'down 1' if lead < 0 else 'tied'}, end {end + 1}, "
                 f"shot stone {stone_label(team * 8)} {math.hypot(sx, sy):.1f} ft out")
        out.append((label, shot, stones, end, score, "textbook: guard your shot stone",
                    [f"guard our {stone_label(team * 8)}"]))
    return out


def classic_spots() -> list:
    from engine.drills import CLASSICS
    out = []
    for d in CLASSICS:
        if d["id"] in CLASSIC_SPOTS:
            pats, note = CLASSIC_SPOTS[d["id"]]
            stones = {int(k): tuple(v) for k, v in d["stones"].items()}
            out.append((f"{d['id']} {d['title']} (stone {d['shot'] + 1})", d["shot"], stones, d["end"], tuple(d["score"]),
                        note, pats))
    return out


def situation(shot: int, stones: dict, end: int, score: tuple, sk: Skill, ice: Ice) -> Situation:
    pos = np.zeros((16, 2))
    pos[:, 1] = 200.0
    alive = np.zeros(16, dtype=bool)
    for i, (x, y) in stones.items():
        pos[i] = (x, y)
        alive[i] = True
    return Situation(pos, alive, shot, 1, end, score, (sk, sk), ice)


def value_after(srch: Searcher, sit: Situation, pos, alive, shot: int, u0, models) -> float:
    """Value for sit.team of the position before `shot` (the model; the exact score after stone 16)."""
    if shot >= 16:
        k0 = max(-KMAX, min(KMAX, int(signed_score(pos, alive, 0))))
        w0 = float(u0[k0 + KMAX])
        return w0 if sit.team == 0 else 1.0 - w0
    v, _ = _position_value(models, sit.ice, pos, alive, shot, sit.hammer, sit.skills, u0, sit.team)
    return float(v)


def deep_values(srch: Searcher, sit: Situation, calls: list, m: int, depth: int, seed: int = 11):
    """Per call and trajectory: (value right after the call's throw, value `depth` stones later with the
    AI playing both sides). Trajectory t uses the same draws for every call."""
    pt, params = srch.path_table(sit), sit.params()
    u0 = srch.win_table(sit).end_value_vector(0, sit.end, sit.score[0] - sit.score[1], sit.hammer)
    models = _worker_models(srch.models_key())
    v1 = np.zeros((len(calls), m))
    vd = np.zeros((len(calls), m))
    for t in range(m):
        for ci, call in enumerate(calls):
            wait_for_ac()
            z = np.random.default_rng([seed, t, 0]).standard_normal(2 + N_SWEEP_DRAWS)
            pos, alive, _ = execute(pt, params, sit.pos, sit.alive, sit.shot, sit.hammer, call, sit.skills[sit.team], z)
            v1[ci, t] = value_after(srch, sit, pos, alive, sit.shot + 1, u0, models)
            k = sit.shot + 1
            while k < min(16, sit.shot + depth):
                s2 = Situation(pos, alive, k, sit.hammer, sit.end, sit.score, sit.skills, sit.ice)
                c2 = srch.choose(s2, budget_s=30.0, top=1)[0].call
                z = np.random.default_rng([seed, t, k - sit.shot]).standard_normal(2 + N_SWEEP_DRAWS)
                pos, alive, _ = execute(pt, params, pos, alive, k, sit.hammer, c2, sit.skills[thrower(k, sit.hammer)], z)
                k += 1
            vd[ci, t] = value_after(srch, sit, pos, alive, k, u0, models)
    return v1, vd


def mean_se(x: np.ndarray) -> tuple[float, float]:
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trajectories", type=int, default=48)
    ap.add_argument("--depth", type=int, default=4,
                    help="stones played before the model scores (1: one-shot only; 0: to the end of the end from stone 12)")
    ap.add_argument("--classics", action="store_true", help="the classic drill spots instead of the openings")
    ap.add_argument("--shotrock", type=int, default=0, help="N random late-end 'guard your shot stone' spots")
    ap.add_argument("--skill", default="", help="line,weight,sweep for both teams (default: yours)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "guard_check.json")
    a = ap.parse_args()
    sk0, ice0 = latest_settings()
    sk = Skill(*(tuple(int(x) for x in a.skill.split(",")) if a.skill else sk0))
    ice = Ice(*ice0)
    srch = Searcher(workers=a.workers)
    out = {"skill": [sk.line, sk.weight, sk.sweep], "ice": list(ice0), "depth": a.depth,
           "trajectories": a.trajectories, "spots": []}
    print(f"skill {out['skill']}, ice {out['ice']}, depth {a.depth}, {a.trajectories} trajectories", flush=True)
    try:
        spots = shotrock_spots(a.shotrock) if a.shotrock else classic_spots() if a.classics else SPOTS
        for label, shot, stones, end, score, note, pats in spots:
            t0 = time.time()
            wait_for_ac()
            sit = situation(shot, stones, end, score, sk, ice)
            alts = [c for c in generate(srch.path_table(sit), sit.pos, sit.alive, sit.shot, sit.hammer, sit.team,
                                        combos=True) if any(pt in c.name for pt in pats)]
            ranked = srch.choose(sit, budget_s=120.0, top=80, extra_calls=alts)
            best = ranked[0]
            full = [s for s in ranked if s.n == best.n]
            pick = {"AI's call": best}
            for pt in pats:
                g = [s for s in full if pt in s.call.name and s.call.name != best.call.name]
                if g:
                    pick[f"best {pt}"] = max(g, key=lambda s: s.wp)
            if any(pt in best.call.name for pt in pats):    # the AI plays the textbook call: compare with its next option
                ng = [s for s in full if not any(pt in s.call.name for pt in pats)]
                if ng:
                    pick["best other call"] = max(ng, key=lambda s: s.wp)
            depth = a.depth if a.depth > 0 else (16 - shot if shot >= (10 if a.shotrock else 11) else 4)
            names = list(pick)
            rec = {"spot": label, "note": note, "depth": depth, "calls": []}
            print(f"\n{label} ({note}; deeper value after {depth} stone{'s' if depth > 1 else ''}"
                  f"{', scored exactly at the end of the end' if shot + depth >= 16 else ''})", flush=True)
            for nm in names:
                s = pick[nm]
                rec["calls"].append({"role": nm, "name": s.call.name, "kind": s.call.kind, "wp": s.wp, "make": s.make})
                print(f"  {nm:18s} {s.call.name[:44]:44s} one-shot {100 * s.wp:5.1f}%  "
                      f"({100 * (s.wp - best.wp):+.1f} vs the AI's call)", flush=True)
            if depth > 1:
                calls = [pick[nm].call for nm in names]
                v1, vd = deep_values(srch, sit, calls, a.trajectories, depth)
                for ci, nm in enumerate(names):
                    d1, _ = mean_se(v1[ci])
                    dd, se = mean_se(vd[ci])
                    eff, eff_se = mean_se(vd[ci] - v1[ci])
                    rec["calls"][ci].update({"one_shot_same_throws": d1, "deep": dd, "deep_se": se,
                                             "depth_effect": eff, "depth_effect_se": eff_se})
                    line = (f"  {nm:18s} one-shot {100 * d1:5.1f}%  deep {100 * dd:5.1f}% ±{100 * se:.1f}  "
                            f"depth effect {100 * eff:+.1f} ±{100 * eff_se:.1f}")
                    if ci > 0:
                        gap, gse = mean_se(vd[ci] - vd[0])
                        gap1, _ = mean_se(v1[ci] - v1[0])
                        rec["calls"][ci].update({"deep_gap": gap, "deep_gap_se": gse, "one_shot_gap": gap1})
                        line += f"  | vs the AI's call: one-shot {100 * gap1:+.1f}, deep {100 * gap:+.1f} ±{100 * gse:.1f}"
                    print(line, flush=True)
            rec["secs"] = round(time.time() - t0, 1)
            out["spots"].append(rec)
            a.out.write_text(json.dumps(out, indent=1))
    finally:
        srch.close()
    gaps = [(c["one_shot_gap"], c["deep_gap"], c["depth_effect"] - r["calls"][0]["depth_effect"])
            for r in out["spots"] for c in r["calls"][1:] if "deep_gap" in c]
    if len(gaps) > 1:
        g = np.array(gaps)
        se = g.std(axis=0, ddof=1) / math.sqrt(len(g))
        print(f"\nOver {len(g)} comparisons, textbook call minus the AI's call: one-shot {100 * g[:, 0].mean():+.1f}, "
              f"played on {100 * g[:, 1].mean():+.1f} ±{100 * se[1]:.1f}; the one-shot value misjudges it by "
              f"{100 * g[:, 2].mean():+.1f} ±{100 * se[2]:.1f} relative to the AI's call", flush=True)
    print(f"\nwrote {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Skill matching: which Chess On Ice skill settings play like your real team.

The game's skill is three dropdowns per team: line (7 of 8 throws within ±X of the broom), weight
(±X ft on draws, ±X s on takeouts) and sweeper strength. This simulates standard shots for every
line x weight setting at four sweeper strengths, with the same execution and sweeping model the AI
plans with, on your ice:
- draw to the button: in the four-foot, and in the house;
- medium centre guard: a usable guard (in the free guard zone, within 3 ft of the spot);
- open hit (normal weight, nose on a stone at the top of the button): taken out, and hit and stay.
`dashboard/skill-match.html` then takes your team's real numbers (out of 10) and finds the
settings whose make rates match them best.

  .venv/bin/python -m engine.skillmatch [--n 240] [--ice 18,25,34,0]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import get_context

import numpy as np

from .game_process import ROOT
from .noise import Skill
from .paths import PathTable
from .physics import Ice, make_params
from .rules import delivered_index, in_house, is_guard, pin_distance
from .search import N_SWEEP_DRAWS, execute
from .shots import W_NORMAL, Call, draw_call

LINE_LABELS = ["±0 inches of broom", "±1 inches of broom", "±2 inches of broom", "±3 inches of broom",
               "±6 inches of broom", "±12 inches of broom", "±18 inches of broom", "±24 inches of broom",
               "±36 inches of broom"]
WEIGHT_LABELS = ["±0 foot draw, ±0 sec takeout", "±1 foot draw, ±⅛ sec takeout", "±2 foot draw, ±¼ sec takeout",
                 "±3 foot draw, ±⅜ sec takeout", "±4 foot draw, ±½ sec takeout", "±6 foot draw, ±¾ sec takeout",
                 "±8 foot draw, ±1 sec takeout", "±10 foot draw, ±1¼ sec takeout", "±12 foot draw, ±1½ sec takeout"]
SWEEP_LABELS = ["14", "12", "10", "8", "6", "4", "3", "2", "1"]
PRESETS = ["Perfect", "Professional", "Expert", "Advanced", "Intermediate-Advanced", "Intermediate",
           "Beginner-Intermediate", "Beginner", "Just learning"]     # the same index on all three dropdowns
SWEEPS = [2, 4, 5, 7]          # 10 ft, 6 ft, 4 ft, 2 ft of carry
SHOT, HAMMER = 6, 1            # after the 5-rock window; team 0 throws


def _setup(ice_idx):
    ice = Ice(*ice_idx)
    pt = PathTable(make_params(ice), stride=4)
    pos = np.zeros((16, 2))
    pos[:, 1] = 200.0
    alive = np.zeros(16, dtype=bool)
    return ice, pt, pos, alive


def _task(args):
    ice_idx, line, weight, sweep, n, seed = args
    ice, pt, pos, alive = _setup(ice_idx)
    sk = Skill(line, weight, sweep)
    params = make_params(ice, (sk.sweeper_strength, sk.sweeper_strength))
    sh = delivered_index(SHOT, HAMMER)
    rng = np.random.default_rng(seed)
    out = {}
    # draws and guards (swept toward the call)
    draw = draw_call(pt, (0.0, 0.0), True, "draw", "draw to the button")
    guard = draw_call(pt, (0.0, 12.0), True, "guard", "medium centre guard")
    z = rng.standard_normal((n, 2 + N_SWEEP_DRAWS))
    f4 = fh = g = 0
    for k in range(n):
        p, a, _ = execute(pt, params, pos, alive, SHOT, HAMMER, draw, sk, z[k])
        if a[sh]:
            d = pin_distance(p[sh, 0], p[sh, 1])
            f4 += d < 2.46
            fh += d < 6.46
        p, a, _ = execute(pt, params, pos, alive, SHOT, HAMMER, guard, sk, z[k])
        if a[sh] and is_guard(p[sh, 0], p[sh, 1]) and abs(p[sh, 0]) < 3.0 and abs(p[sh, 1] - 12.0) < 3.0:
            g += 1
    out.update(draw4=f4 / n, house=fh / n, guard=g / n)
    if sweep == SWEEPS[0]:      # hits aren't swept: one strength is enough
        hp, ha = pos.copy(), alive.copy()
        hp[8] = (0.0, 1.0)
        ha[8] = True
        bx = pt.broom_for_hit(W_NORMAL, True, hp[8], 0.0)
        hit = Call("hit", "open hit", bx, W_NORMAL, True, 0, 1, 0, 0.0, (0.0, 1.0), 8)
        z = rng.standard_normal((n, 2 + N_SWEEP_DRAWS))
        h = hs = 0
        for k in range(n):
            p, a, _ = execute(pt, params, hp, ha, SHOT, HAMMER, hit, sk, z[k])
            if not a[8]:
                h += 1
                hs += bool(a[sh] and in_house(p[sh, 0], p[sh, 1]))
        out.update(hit=h / n, stay=hs / n)
    return (line, weight, sweep), out


def table(ice_idx, n: int, workers: int) -> dict:
    jobs = [(tuple(ice_idx), li, wi, sw, n, 1000 * li + 10 * wi + sw) for sw in SWEEPS for li in range(9) for wi in range(9)]
    _setup(ice_idx)                       # compile the numba kernels before forking
    rows = {}
    with get_context("fork").Pool(workers) as pool:
        for key, out in pool.imap_unordered(_task, jobs, chunksize=4):
            rows[key] = out
    hits = {(li, wi): {k: rows[(li, wi, SWEEPS[0])][k] for k in ("hit", "stay")} for li in range(9) for wi in range(9)}
    data = []
    for (li, wi, sw), out in sorted(rows.items()):
        data.append({"line": li, "weight": wi, "sweep": sw, "draw4": round(out["draw4"], 3),
                     "house": round(out["house"], 3), "guard": round(out["guard"], 3),
                     "hit": round(hits[(li, wi)]["hit"], 3), "stay": round(hits[(li, wi)]["stay"], 3)})
    return {"ice": list(ice_idx), "n": n, "rows": data, "line_labels": LINE_LABELS, "weight_labels": WEIGHT_LABELS,
            "sweep_labels": SWEEP_LABELS, "sweeps": SWEEPS, "presets": PRESETS,
            "made": time.strftime("%Y-%m-%d")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=240, help="throws per shot and setting")
    ap.add_argument("--ice", default="", help="curl,hog-hog,split,split type indices (default: your latest game)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args(argv)
    if a.ice:
        ice_idx = [int(v) for v in a.ice.split(",")]
    else:
        from .drills import latest_settings
        ice_idx = latest_settings()[1]
    t0 = time.time()
    tab = table(ice_idx, a.n, a.workers)
    out_json = ROOT / "data" / "skill_table.json"
    out_json.write_text(json.dumps(tab))
    page = (ROOT / "dashboard" / "skill-match.template.html").read_text()
    html = page.replace("/*__TABLE__*/null", json.dumps(tab))
    (ROOT / "dashboard" / "skill-match.html").write_text(html)
    print(f"{len(tab['rows'])} settings simulated in {time.time() - t0:.0f}s -> dashboard/skill-match.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

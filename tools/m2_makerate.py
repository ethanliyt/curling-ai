"""M2 validation: do the replica's make rates under execution error match the game's?

Sets up a position in the real game (headless), then throws the same engine-generated calls
many times (Undo between throws) and compares the game's make rate with the replica's Monte
Carlo estimate from the identical position, call and skill.

  .venv/bin/python tools/m2_makerate.py --trials 200 --skill 4
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.bridge_client import BridgeClient  # noqa: E402
from engine.game_process import ROOT, launch, stop  # noqa: E402
from engine.noise import NormalSampler  # noqa: E402
from engine.paths import PathTable  # noqa: E402
from engine.physics import Position  # noqa: E402
from engine.rules import delivered_index  # noqa: E402
from engine.search import N_SWEEP_DRAWS, Situation, execute, made  # noqa: E402
from engine.shots import draw_call, generate  # noqa: E402

SETUP = [((0.0, 12.0), False), ((0.6, 0.4), True), ((-1.2, 2.0), False)]   # guard, draw, draw


def pick_tests(pt, sit):
    calls = generate(pt, sit.pos, sit.alive, sit.shot, sit.hammer, sit.team)
    tests = []
    for want in ("hit", "draw", "freeze", "come-around"):
        cands = [c for c in calls if c.kind == want and c.weight != 34]
        if want == "draw":
            cands.sort(key=lambda c: math.hypot(*c.target))
        if cands:
            tests.append(cands[0])
    return tests[:3]


def replica_rate(pt, sit, call, n=3000):
    params = sit.params()
    z = NormalSampler(dims=2 + N_SWEEP_DRAWS, seed=11).get(n)
    shooter = delivered_index(sit.shot, sit.hammer)
    hits = 0
    for j in range(n):
        p, a, _ = execute(pt, params, sit.pos, sit.alive, sit.shot, sit.hammer, call, sit.skills[sit.team], z[j])
        hits += made(call, p, a, shooter)
    return hits / n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--skill", type=int, default=4)
    args = ap.parse_args()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    proc = launch(headless=True, log_file=ROOT / "build" / f"player_mr_{stamp}.log")
    client = BridgeClient(log_path=ROOT / "data" / "games" / f"makerate_{stamp}.jsonl").connect(timeout=120)
    results = []
    try:
        client.wait_for("hello", timeout=30)
        client.send("config", ai_teams=[0, 1], display_delay=0, auto_next_end=False, match_mode=False,
                    enforce_no_tick=False)
        s = args.skill
        client.send("start_game", skills=[[s, s, s], [s, s, s]], scenario="Positions A;B")   # blue hammer
        client.send("timescale", value=50)
        pt = None
        tests, test_i, done_i, sit0 = [], 0, 0, None
        outcomes: list[list[bool]] = []
        while True:
            msg = client.recv(timeout=180)
            t = msg.get("type")
            if t == "turn":
                st = msg["state"]
                sit = Situation.from_state(st)
                if pt is None:
                    pt = PathTable(sit.params(), stride=4)
                if st["shot"] < len(SETUP):
                    tgt, cw = SETUP[st["shot"]]
                    c = draw_call(pt, tgt, cw, "draw", "setup") or draw_call(pt, tgt, not cw, "draw", "setup")
                    client.send("play", turn_id=msg["turn_id"], delay=0, **c.to_play())
                    continue
                if sit0 is None:
                    sit0 = sit
                    tests = pick_tests(pt, sit0)
                    outcomes = [[] for _ in tests]
                    print("position fixed at shot", st["shot"] + 1, "; testing:", [c.name for c in tests], flush=True)
                client.send("play", turn_id=msg["turn_id"], delay=0, **tests[test_i].to_play())
            elif t == "shot_result" and sit0 is not None and msg["shot"] == sit0.shot:
                after = Position.from_final(msg["final"])
                shooter = delivered_index(sit0.shot, sit0.hammer)
                outcomes[test_i].append(bool(made(tests[test_i], after.pos, after.alive, shooter)))
                done_i += 1
                if len(outcomes[test_i]) >= args.trials:
                    test_i += 1
                    if test_i >= len(tests):
                        break
                client.send("undo")
            elif t == "error":
                print("bridge error:", msg.get("msg"), flush=True)
        for call, outs in zip(tests, outcomes):
            g = float(np.mean(outs))
            se = math.sqrt(max(g * (1 - g), 1e-9) / len(outs))
            r = replica_rate(pt, sit0, call)
            results.append({"call": call.name, "game": g, "game_se": se, "replica": r, "n": len(outs)})
            print(f"{call.name:45s} game {g:.3f} ± {1.96 * se:.3f}   replica {r:.3f}   diff {r - g:+.3f}", flush=True)
        (ROOT / "docs" / "makerate_results.json").write_text(json.dumps(results, indent=1))
        client.send("quit")
    finally:
        time.sleep(1)
        stop(proc)
        client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

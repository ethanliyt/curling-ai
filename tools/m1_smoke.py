"""M1 smoke test: a full AI-vs-AI game through the real game, driven by a dummy policy.

Run from the project root:  .venv/bin/python tools/m1_smoke.py [--games N] [--skill 4]

Checks: the patched app starts, the bridge connects, state is exported, both teams'
stones are thrown through the game's own controls, ends advance, the game finishes,
and logged thrown-vs-attempted errors match the game's noise model (SPEC §5).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import constants as C  # noqa: E402
from engine.bridge_client import BridgeClient  # noqa: E402
from engine.game_process import ROOT, launch, stop  # noqa: E402


def ice_indices(options: dict) -> list[int]:
    """Indices for 4.5 ft curl, 14.5 s hog-to-hog, 3.0 s split, backline-to-hog (clamped)."""
    def clamp(name, idx):
        n = len((options.get(name) or {}).get("options", [])) or (idx + 1)
        return max(0, min(idx, n - 1))
    return [clamp("DropdownFeetOfCurl", 18), clamp("DropdownSecondsHogToHog", 25),
            clamp("DropdownSecondsSplitTime", 20), 0]


def play_game(client: BridgeClient, skill: int, results: list, verbose: bool) -> dict:
    curl_ft = None
    while True:
        msg = client.recv(timeout=180)
        t = msg.get("type")
        if t == "turn":
            st = msg["state"]
            if curl_ft is None:
                curl_ft = C.ice_curl_ft(st["ice"][0])
            # dummy policy: draw to the button, alternating handles
            cw = st["shot"] % 4 >= 2
            broom = curl_ft if cw else -curl_ft
            client.send("play", turn_id=msg["turn_id"], broom_x=round(broom * 120) / 120, weight=15,
                        handle="CW" if cw else "CCW", line_tol=0, weight_tol=1, delay=0,
                        banner="dummy: draw to the button", sweep={"mode": "none"})
        elif t == "r7_violation":
            if msg.get("victim_is_ai"):
                client.send("r7_choice", choice="restore")
            print(f"  R7 violation end {msg['end']} shot {msg['shot']} -> restore")
        elif t == "shot_result":
            results.append(msg)
        elif t == "end_result":
            print(f"  end {msg['end'] + 1}: {msg['scores']}  total {msg['totals']}")
        elif t == "game_over":
            return msg
        elif t == "error":
            print("  bridge error:", msg.get("msg"))
        elif verbose:
            print("  <-", t)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=1)
    ap.add_argument("--skill", type=int, default=4)
    ap.add_argument("--timescale", type=float, default=50.0)
    ap.add_argument("--window", action="store_true", help="show the game window instead of batch mode")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = ROOT / "data" / "games"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_results: list = []
    for g in range(args.games):
        log = out_dir / f"m1_{stamp}_g{g}.jsonl"
        proc = launch(headless=not args.window, log_file=ROOT / "build" / f"player_m1_{g}.log")
        client = BridgeClient(log_path=log).connect(timeout=120)
        try:
            hello = client.wait_for("hello", timeout=30)
            print(f"game {g}: connected, unity {hello.get('unity')}, batchmode={hello.get('batchmode')}")
            client.send("get_options")
            opts = client.wait_for("options", timeout=10)
            if g == 0:
                for k in ("DropdownWeightTolerance", "DropdownLineTolerance", "DropdownFeetOfCurl",
                          "DropdownSecondsHogToHog", "DropdownSecondsSplitTime", "DropdownTypeOfSplitTime",
                          "DropdownThrower1Line2Sigma"):
                    o = opts.get(k) or {}
                    labels = o.get("options", [])
                    print(f"  {k}: value={o.get('value')} n={len(labels)} first={labels[:3]} last={labels[-2:]}")
            client.send("config", ai_teams=[0, 1], display_delay=0, auto_next_end=True,
                        auto_next_end_delay=0.2, match_mode=True, enforce_no_tick=True)
            client.wait_for("config_ok", timeout=10)
            s = args.skill
            client.send("start_game", skills=[[s, s, s], [s, s, s]], ice=ice_indices(opts))
            client.wait_for("game_started", timeout=10)
            client.send("timescale", value=args.timescale)
            t0 = time.time()
            results: list = []
            over = play_game(client, s, results, args.verbose)
            print(f"game {g}: over in {time.time() - t0:.0f}s, totals {over['totals']}, "
                  f"{len(results)} shots logged -> {log.name}")
            all_results += results
            client.send("quit")
        finally:
            client.close()
            time.sleep(1.0)
            stop(proc)

    # noise check on thrown vs attempted (SPEC §5)
    line_err = [r["thrown"]["broom_x"] - r["attempted"]["broom_x"] for r in all_results if r["thrown"]["spin"]]
    dist_err = [r["thrown"]["distance"] - r["attempted"]["distance"] for r in all_results if r["thrown"]["spin"]]
    if len(line_err) > 10:
        s = args.skill
        print(f"line error sd {statistics.pstdev(line_err):.4f} ft (model {C.LINE_2SIGMA[s] / 1.5:.4f}), "
              f"mean {statistics.fmean(line_err):+.4f}")
        print(f"distance error sd {statistics.pstdev(dist_err):.3f} ft (model draw {C.DRAW_WEIGHT_2SIGMA[s] / 1.5:.3f}), "
              f"mean {statistics.fmean(dist_err):+.3f} (neutral tolerance -> expect ~0)")
    (out_dir / f"m1_{stamp}_summary.json").write_text(json.dumps(
        {"games": args.games, "skill": args.skill, "shots": len(all_results)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

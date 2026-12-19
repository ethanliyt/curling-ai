"""M4 visual test: a windowed game where a scripted 'human' (yellow) uses the coach.

For yellow's first shots the script: loads a call into the game's controls, asks for a hint,
locks the call (quiz), sets an intent target, throws, and receives broom/weight feedback.
Blue is the AI. Screenshots are captured inside the game into build/shots/.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.bridge_client import BridgeClient  # noqa: E402
from engine.game_process import ROOT, launch, stop  # noqa: E402
from engine.server import Engine  # noqa: E402

SHOTS = ROOT / "build" / "shots"


def snap(client, name):
    SHOTS.mkdir(parents=True, exist_ok=True)
    client.send("screenshot", path=str(SHOTS / f"{name}.png"))
    time.sleep(0.8)


def main() -> int:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    proc = launch(headless=False, log_file=ROOT / "build" / f"player_m4_{stamp}.log", width=1440, height=900)
    client = BridgeClient(log_path=ROOT / "data" / "games" / f"m4_{stamp}.jsonl").connect(timeout=120)
    eng = Engine(client, ai_teams=[1], think_s=4.0, display_delay=2.0, heuristic_teams=[], auto_next_end=True)
    yellow_turns = 0
    try:
        client.wait_for("hello", timeout=30)
        eng.configure()
        # "Positions B;A;" = yellow (A) has the hammer, no stones (the trailing ';' avoids the
        # game's ImportScenario index bug, SPEC §6)
        client.send("start_game", skills=[[4, 4, 4], [4, 4, 4]], scenario="Positions B;A;")
        client.send("timescale", value=2.0)
        deadline = time.time() + 600
        while time.time() < deadline and yellow_turns < 3:
            msg = client.recv(timeout=120)
            t = msg.get("type")
            if t in ("state", "turn") and msg.get("state", {}).get("started"):
                eng.note_state(msg)         # the latest state before the stone's delivery (as Engine.handle does)
            if t == "turn":
                eng.on_turn(msg)
                time.sleep(0.6)
                snap(client, f"ai_call_{msg['state']['shot']}")
            elif t == "state" and msg["reason"] == "rock_in_hack" and msg["state"]["team_to_throw"] == 0:
                st = msg["state"]
                key = (st["end"], st["shot"])
                # a slightly misjudged button draw: not enough ice
                client.send("show_call", broom_x=-3.75, weight=15, handle="CCW", line_tol=0, weight_tol=1)
                time.sleep(0.5)
                eng.on_ui({"action": "hint", "state": st})
                time.sleep(0.5)
                snap(client, f"hint_{st['shot']}")
                ctrl = {"broom_x": -3.75, "weight": 15, "handle": "CCW", "line_tol": 0, "weight_tol": 1}
                eng.on_ui({"action": "lock_call", "controls": ctrl, "state": st})
                time.sleep(0.5)
                snap(client, f"quiz_{st['shot']}")
                eng.intent[key] = (0.0, 0.0)
                client.send("intent", x=0.0, y=0.0)
                client.send("deliver")
                yellow_turns += 1
            elif t == "r7_violation":
                eng.on_r7(msg)
                print(f"no-tick violation on shot {msg['shot'] + 1}; victim {'AI' if msg['victim_is_ai'] else 'human'}")
                if not msg["victim_is_ai"]:
                    client.send("r7_choice", choice="restore")
            elif t == "delivered":
                eng.delivered[(msg["end"], msg["shot"])] = msg
            elif t == "shot_result":
                eng.on_shot_result(msg)
                if msg["team"] == 0:
                    time.sleep(0.5)
                    snap(client, f"feedback_{msg['shot']}")
            elif t == "error":
                print("bridge error:", msg.get("msg"))
        print("done; screenshots in", SHOTS)
    finally:
        eng.searcher.close()
        try:
            client.send("quit")
        except Exception:
            pass
        time.sleep(1.5)
        stop(proc)
        client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

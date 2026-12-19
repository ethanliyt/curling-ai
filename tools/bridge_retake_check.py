"""Automated check of retakes and the bridge's turn handling, against a headless copy of the game.

Plays a few stones through the bridge the way a game does (your stones with `deliver`, the AI's with
`play`, the game's own buttons with `click_button`) and checks what the bridge reports and what the
game's controls show:

  - a call written into the controls stays as written (the game used to flip the handle to the broom
    side's default a frame later, and mirror a broom near the centre line);
  - a retake (the game's Undo) is flagged, starts from the call as it was thrown, tolerances included,
    and its result is reported again;
  - an AI call that lands in the frame of the Undo is refused and doesn't touch your controls;
  - Re-Sweep stays locked;
  - a retake of an end's LAST stone is seen (state, delivery, result, end result, the AI's turn), and
    the end is scored again from scratch (the game keeps the old score if the re-throw blanks the end);
  - THROW is locked while the sheet turns round at the start of an end;
  - what happens while the engine is disconnected is replayed when it connects again;
  - no-tick: a centre guard moved off the line is reported, the unanswered choice is asked again
    after a reconnect, an Undo voids it, and "restore" puts the stones back.

  .venv/bin/python tools/bridge_retake_check.py "<path to a copy of the app>" [port] [-v]

Use a copy with its own bundle id (so the game's saved settings are untouched) and a free port.
Takes about a minute and a half; the game runs without a window.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.bridge_client import BridgeClient, BridgeClosed  # noqa: E402

VERBOSE = "-v" in sys.argv
SPEED = 4.0                      # the game's own fast-forward (does not change the physics)
DRAW = {"broom_x": 1.5, "weight": 12, "handle": "CCW", "line_tol": 0, "weight_tol": 0, "sweep": {"mode": "none"}}
# a call the game used to change by itself: the handle is not the broom side's default (right of
# centre is clockwise), and neither tolerance is the default the game's Undo falls back to
MINE = {"broom_x": 1.018, "weight": 12, "handle": "CCW", "line_tol": 1, "weight_tol": 2}
NEAR_CENTRE = {"broom_x": -0.058, "weight": 12, "handle": "CCW", "line_tol": 0, "weight_tol": 0}
THROUGH = {"broom_x": 0.5, "weight": 40, "handle": "CW", "line_tol": 0, "weight_tol": 1}


def show(m: dict) -> None:
    if not VERBOSE:
        return
    st = m.get("state") or {}
    print(f"    < {m.get('type')} {m.get('reason', '')} {m.get('msg', '')} shot={st.get('shot', m.get('shot'))}"
          f"{' retake' if m.get('retake') else ''}{' replayed' if m.get('replayed') else ''}", flush=True)


def wait(client: BridgeClient, pred, what: str, timeout: float = 90.0, seen: list | None = None) -> dict:
    """The first message that satisfies pred; the ones before it go to `seen` when given."""
    t_end = time.time() + timeout
    while time.time() < t_end:
        try:
            m = client.recv(timeout=max(0.1, t_end - time.time()))
        except BridgeClosed:
            raise
        except Exception:
            continue
        show(m)
        if pred(m):
            return m
        if seen is not None:
            seen.append(m)
    raise TimeoutError(f"timed out waiting for {what}")


def is_state(m: dict, shot: int | None = None, reason: str | None = None) -> bool:
    return (m.get("type") == "state" and (reason is None or m.get("reason") == reason)
            and (shot is None or (m.get("state") or {}).get("shot") == shot))


def state_now(client: BridgeClient) -> dict:
    client.send("get_state")
    return wait(client, lambda m: is_state(m, reason="request"), "the requested state", timeout=15)["state"]


def controls(client: BridgeClient) -> dict:
    return state_now(client)["controls"]


def same_call(c: dict, call: dict, tol: float = 0.002) -> bool:
    return (abs(c["broom_x"] - call["broom_x"]) <= tol and c["weight"] == call["weight"] and c["handle"] == call["handle"]
            and c["line_tol"] == call["line_tol"] and c["weight_tol"] == call["weight_tol"])


def brief(c: dict) -> str:
    return f"broom {c['broom_x']:+.3f} weight {c['weight']} {c['handle']} line_tol {c['line_tol']} weight_tol {c['weight_tol']}"


def main() -> int:
    args = [a for a in sys.argv[1:] if a != "-v"]
    app = Path(args[0])
    port = int(args[1]) if len(args) > 1 else 47400
    exe = next((app / "Contents" / "MacOS").iterdir())
    log = Path(os.environ.get("TMPDIR", "/tmp")) / "bridge_retake_check_player.log"
    proc = subprocess.Popen([str(exe), "-batchmode", "-logFile", str(log)], env={**os.environ, "CURLING_BRIDGE_PORT": str(port)},
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    client = BridgeClient(port=port)
    results = []

    def check(name: str, ok: bool, detail: str = ""):
        results.append(bool(ok))
        print(f"{'PASS' if ok else 'FAIL'}  {name}{(': ' + detail) if detail else ''}", flush=True)

    def together(*cmds: dict) -> None:
        """Send several commands in one packet, so the bridge reads them in the same frame."""
        client.sock.sendall("".join(json.dumps(c) + "\n" for c in cmds).encode("utf-8"))

    try:
        client.connect(timeout=120)
        wait(client, lambda m: m.get("type") == "hello", "hello")
        client.send("config", ai_teams=[1], display_delay=0.0, auto_next_end=False, match_mode=True,
                    enforce_no_tick=True, auto_sweep_teams=[], drill_mode=False)
        client.send("start_game", skills=[[0, 0, 0], [0, 0, 0]])     # no execution error: throws repeat exactly
        client.send("timescale", value=SPEED)
        first = wait(client, lambda m: m.get("type") in ("state", "turn") and (m.get("state") or {}).get("shot") == 0,
                     "the first stone in the hack")
        if first.get("type") == "turn" or first["state"].get("team_to_throw") == 1:     # Yellow has the hammer
            t0 = first if first.get("type") == "turn" else wait(client, lambda m: m.get("type") == "turn", "AI turn")
            client.send("play", turn_id=t0["turn_id"], delay=0.0, banner="AI test", **DRAW)
            wait(client, lambda m: m.get("type") == "shot_result" and m.get("shot") == 0, "the AI's first stone")
            mine_st = wait(client, lambda m: is_state(m, reason="rock_in_hack") and m["state"].get("team_to_throw") == 0,
                           "your stone in the hack")
        else:                                                                            # Blue has the hammer
            mine_st = first
        h = mine_st["state"]["shot"]

        # ---- a call written into the controls stays as written
        time.sleep(0.5)
        client.send("show_call", **NEAR_CENTRE)
        time.sleep(0.5)
        c = controls(client)
        check("a broom just left of centre stays on its side", same_call(c, NEAR_CENTRE), brief(c))
        client.send("show_call", **MINE)
        time.sleep(0.5)
        c = controls(client)
        check("a loaded call keeps its handle and tolerances", same_call(c, MINE), brief(c))

        # ---- retake of a mid-end stone, with the AI's call landing in the frame of the Undo
        client.send("deliver")
        wait(client, lambda m: m.get("type") == "shot_result" and m.get("shot") == h, "result of your throw")
        turn = wait(client, lambda m: m.get("type") == "turn", "the AI's turn")
        check("AI's turn after your stone", turn["state"]["shot"] == h + 1)
        time.sleep(0.5)
        seen: list = []
        together({"cmd": "click_button", "name": "ButtonUndo"},
                 {"cmd": "play", "turn_id": turn["turn_id"], "delay": 0.0, "banner": "late", **DRAW})
        back = wait(client, lambda m: is_state(m, shot=h, reason="rock_in_hack"), "the retake state", seen=seen)
        clicked = next((m for m in seen if m.get("type") == "clicked"), {})
        check("Undo works in a match game", bool(clicked.get("ok")), str(clicked))
        check("bridge flags the retake", back.get("retake") is True)
        errs = [m.get("msg", "") for m in seen if m.get("type") == "error"]
        check("an AI call landing with the Undo is refused", any("stale" in e for e in errs), "; ".join(errs) or "no error")
        check("the retake starts from your call as thrown", same_call(back["state"]["controls"], MINE),
              brief(back["state"]["controls"]))
        time.sleep(0.5)
        c = controls(client)
        check("and it is still there half a second later", same_call(c, MINE), brief(c))
        client.send("click_button", name="ButtonReSweep")
        rs = wait(client, lambda m: m.get("type") == "clicked", "Re-Sweep click")
        check("Re-Sweep stays locked", rs.get("found") is True and rs.get("ok") is False, str(rs))
        client.send("play", turn_id=turn["turn_id"], delay=0.0, banner="stale", **DRAW)
        err = wait(client, lambda m: m.get("type") == "error", "stale-turn error", timeout=10)
        check("the AI's stale call is refused", "stale" in err.get("msg", ""), err.get("msg", ""))
        client.send("show_call", **{**DRAW, "broom_x": -1.5, "handle": "CW"})
        time.sleep(0.3)
        client.send("deliver")
        res = wait(client, lambda m: m.get("type") in ("shot_result", "turn"), "the retaken stone's result")
        check("the retaken stone's result is reported", res.get("type") == "shot_result" and res.get("shot") == h,
              res.get("type"))
        turn2 = res if res.get("type") == "turn" else wait(client, lambda m: m.get("type") == "turn", "the AI's new turn")
        check("a new AI turn follows", turn2["turn_id"] != turn["turn_id"] and turn2["state"]["shot"] == h + 1)
        client.send("play", turn_id=turn2["turn_id"], delay=0.0, banner="AI test", **DRAW)
        r1 = wait(client, lambda m: m.get("type") == "shot_result" and m.get("shot") == h + 1, "the AI stone's result")
        check("the AI then throws normally", r1.get("team") == 1)
        wait(client, lambda m: is_state(m, shot=h + 2, reason="rock_in_hack"), "the next stone in the hack")

        # ---- retake of an end's last stone (yours): an empty sheet with the last stone to come
        client.send("config", ai_teams=[])
        client.send("drill_setup", stones=[None] * 15)
        last = wait(client, lambda m: is_state(m, shot=15, reason="rock_in_hack"), "the last stone in the hack")
        end = last["state"]["end"]
        me = last["state"]["team_to_throw"]
        default_call = dict(last["state"]["controls"])       # the game's own default: a draw to the button
        time.sleep(0.3)
        client.send("deliver")
        wait(client, lambda m: m.get("type") == "shot_result" and m.get("shot") == 15, "the last stone's result")
        er1 = wait(client, lambda m: m.get("type") == "end_result", "the end's result")
        check("the default draw scores one", er1["scores"][me] == 1 and er1["scores"][1 - me] == 0, str(er1["scores"]))
        time.sleep(0.5)
        client.send("click_button", name="ButtonUndo")
        wait(client, lambda m: m.get("type") == "clicked", "Undo click")
        try:
            back = wait(client, lambda m: is_state(m, shot=15, reason="rock_in_hack"), "the last stone back in the hack", timeout=10)
        except TimeoutError:
            back = None
        check("a retake of the end's last stone is seen", back is not None and back.get("retake") is True,
              "no state came" if back is None else "")
        if back is None:
            raise RuntimeError("the last-stone retake was not reported: stopping here")
        sc = back["state"]["scores"]
        check("the end's score is cleared until it is scored again",
              sc[0][end] == 0 and sc[1][end] == 0 and back["state"]["totals"] == [0, 0], f"{sc[0][end]}-{sc[1][end]}")
        check("the last stone's retake starts from its call", same_call(back["state"]["controls"], default_call),
              brief(back["state"]["controls"]))
        client.send("show_call", **THROUGH)                 # this time straight through the house: a blank end
        time.sleep(0.3)
        client.send("deliver")
        seen = []
        er2 = wait(client, lambda m: m.get("type") == "end_result", "the end's second result", seen=seen)
        check("the re-throw's delivery is reported", any(m.get("type") == "delivered" and m.get("shot") == 15 for m in seen))
        check("the re-throw's result is reported", any(m.get("type") == "shot_result" and m.get("shot") == 15 for m in seen))
        check("the end is scored again: a blank", er2["scores"] == [0, 0] and er2["totals"] == [0, 0], str(er2["scores"]))

        # ---- the same when the last stone is the AI's: it must be asked to throw again
        client.send("click_button", name="ButtonUndo")
        wait(client, lambda m: m.get("type") == "clicked", "Undo click")
        wait(client, lambda m: is_state(m, shot=15, reason="rock_in_hack"), "the last stone back again", timeout=10)
        client.send("config", ai_teams=[0, 1])
        ta = wait(client, lambda m: m.get("type") == "turn", "the AI's turn for the last stone", timeout=10)
        client.send("play", turn_id=ta["turn_id"], delay=0.0, banner="AI last stone", **default_call)
        wait(client, lambda m: m.get("type") == "end_result", "the end's third result")
        time.sleep(0.5)
        client.send("click_button", name="ButtonUndo")
        wait(client, lambda m: m.get("type") == "clicked", "Undo click")
        try:
            tb = wait(client, lambda m: m.get("type") == "turn", "the AI's new turn for the last stone", timeout=10)
        except TimeoutError:
            tb = None
        check("the AI is asked to throw its last stone again",
              tb is not None and tb["turn_id"] != ta["turn_id"] and tb["state"]["shot"] == 15)
        if tb is not None:
            client.send("play", turn_id=tb["turn_id"], delay=0.0, banner="AI last stone", **default_call)
            er4 = wait(client, lambda m: m.get("type") == "end_result", "the end's fourth result")
            check("and its end result is reported again", er4["end"] == end and sum(er4["scores"]) == 1, str(er4["scores"]))

            # ---- THROW is locked while the sheet turns round for the next end
            client.send("next_end")
            time.sleep(0.25)                                 # a double-click's second click
            client.send("click_button", name="ButtonDeliverStone")
            seen = []
            nxt = wait(client, lambda m: m.get("type") == "turn", "the first turn of the next end", timeout=30, seen=seen)
            check("a click on THROW while the sheet turns throws nothing",
                  nxt["state"]["end"] == end + 1 and nxt["state"]["shot"] == 0
                  and not any(m.get("type") == "shot_result" for m in seen), f"first turn is stone {nxt['state']['shot'] + 1}")

            # ---- what happens while the engine is away is replayed when it is back
            client.send("play", turn_id=nxt["turn_id"], delay=0.0, banner="AI test", **DRAW)
            wait(client, lambda m: m.get("type") == "delivered", "the delivery")
            client.sock.shutdown(socket.SHUT_RDWR)           # the engine goes away with the stone on its way
            client.close()
            time.sleep(1.0 + 40.0 / SPEED)
            client = BridgeClient(port=port)
            client.connect(timeout=30)
            seen = []
            wait(client, lambda m: is_state(m, reason="connected"), "the state on reconnect", timeout=30, seen=seen)
            replayed = [m for m in seen if m.get("replayed")]
            check("the stone's result from the gap is replayed",
                  any(m.get("type") == "shot_result" and m.get("shot") == 0 for m in replayed),
                  ", ".join(f"{m.get('type')}" for m in replayed) or "nothing replayed")
            check("replayed messages come before the current state, hello first",
                  bool(seen) and seen[0].get("type") == "hello" and all(m.get("replayed") for m in seen[1:]))

            # ---- no-tick: their centre guard is on the ice and the second stone of the end ticks it
            client.send("config", ai_teams=[])
            client.send("drill_setup", stones=[[0.0, 12.0]])
            g0 = wait(client, lambda m: is_state(m, shot=1, reason="rock_in_hack"), "the stone after the guard", timeout=30)
            thrower = g0["state"]["team_to_throw"]

            def stone(st: dict, team: int, n: int = 0) -> dict:
                return next(x for x in st["stones"] if x["team"] == team and x["n"] == n)

            def throw_tick(call: dict) -> dict | None:
                client.send("show_call", **call)
                time.sleep(0.3)
                client.send("deliver")
                before: list = []
                wait(client, lambda m: is_state(m, shot=2, reason="rock_in_hack"), "the stone after the tick", seen=before)
                return next((m for m in before if m.get("type") == "r7_violation"), None)

            viol, tick = None, {}
            for bx in (-3.5, -3.0, -4.0, -2.5, -4.5, -2.0, -1.5):       # a draw that clips the guard
                tick = {"broom_x": bx, "weight": 15, "handle": "CCW", "line_tol": 0, "weight_tol": 0}
                viol = throw_tick(tick)
                if viol is not None:
                    break
                client.send("click_button", name="ButtonUndo")
                wait(client, lambda m: is_state(m, shot=1, reason="rock_in_hack"), "the miss taken back", timeout=15)
            check("a centre guard moved off the line is a no-tick violation",
                  viol is not None and viol["victim"] == 1 - thrower and viol["moved"] == [[1 - thrower, 0]],
                  f"broom {tick['broom_x']:+.1f}" if viol is not None else "no call moved the guard off the line")
            if viol is not None:
                check("the choice is pending and THROW is locked", state_now(client)["r7_pending"] is True)
                client.sock.shutdown(socket.SHUT_RDWR)           # the engine restarts before the choice is made
                client.close()
                time.sleep(1.0)
                client = BridgeClient(port=port)
                client.connect(timeout=30)
                again = wait(client, lambda m: m.get("type") == "r7_violation", "the violation again", timeout=15)
                check("an unanswered no-tick choice is asked again after a reconnect",
                      again["shot"] == viol["shot"] and again["moved"] == viol["moved"])
                client.send("click_button", name="ButtonUndo")   # the game's own Undo with the prompt up
                back = wait(client, lambda m: is_state(m, shot=1, reason="rock_in_hack"), "the tick taken back", timeout=15)
                g = stone(back["state"], 1 - thrower)
                check("an Undo voids the no-tick choice and puts the guard back",
                      back["state"]["r7_pending"] is False and abs(g["x"]) < 0.02 and abs(g["y"] - 12.0) < 0.02,
                      f"guard at ({g['x']:+.2f}, {g['y']:.2f})")
                v2 = throw_tick(tick)
                check("the same tick thrown again is a violation again", v2 is not None)
                client.send("r7_choice", choice="restore")
                rs = wait(client, lambda m: is_state(m, reason="r7_restored"), "the restored position", timeout=15)
                g, d = stone(rs["state"], 1 - thrower), stone(rs["state"], thrower)
                check("restore puts the guard back and takes the stone off",
                      abs(g["x"]) < 0.02 and abs(g["y"] - 12.0) < 0.02 and not d["in_play"]
                      and rs["state"]["r7_pending"] is False and rs["state"]["shot"] == 2,
                      f"guard at ({g['x']:+.2f}, {g['y']:.2f}), their stone {'in play' if d['in_play'] else 'off'}")
    except Exception as e:
        check("check ran to the end", False, repr(e))
    finally:
        try:
            client.send("quit")
        except Exception:
            pass
        time.sleep(1.0)
        if proc.poll() is None:
            proc.terminate()
        client.close()
    errors = 0
    try:
        errors = sum(("Exception" in line and "CurlingBridge" in line) or line.startswith("[CurlingBridge] overlay action failed")
                     for line in log.read_text(errors="replace").splitlines())
    except OSError:
        pass
    check("no bridge exception in the game's log", errors == 0, f"{errors} lines in {log}" if errors else "")
    print(f"{sum(results)}/{len(results)} checks passed")
    return 0 if results and all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

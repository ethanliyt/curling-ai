"""End-to-end smoke run: the real engine (engine.server.Engine) against a test copy of the game,
headless, for one end. A scripted "you" throws Yellow: asks for a hint and a
grade on the second stone, takes a stone back while the AI thinks, takes the end's last stone back,
and the engine is restarted once with one of your stones on its way.

  .venv/bin/python tools/e2e_smoke.py "<path to a copy of the app>" [port]

Use a copy of the app with its own bundle id (build/test/build_test_app.sh builds one from the
current sources) and a free port. Logs go to a new temporary folder, named at the end.
Takes about two and a half minutes.
"""
from __future__ import annotations

import contextlib
import io
import os
import threading
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.bridge_client import BridgeClient, BridgeClosed  # noqa: E402
from engine.server import Engine  # noqa: E402

SPEED = 4.0
HUMAN, AI = 0, 1
CALLS = [  # your calls, by stone number (the game throws them with your team's error)
    {"broom_x": -4.5, "weight": 15, "handle": "CCW", "line_tol": 0, "weight_tol": 0},
    {"broom_x": 3.2, "weight": 12, "handle": "CW", "line_tol": 0, "weight_tol": 0},
    {"broom_x": 1.018, "weight": 14, "handle": "CCW", "line_tol": 1, "weight_tol": 2},
    {"broom_x": -2.0, "weight": 30, "handle": "CCW", "line_tol": 0, "weight_tol": 1},
    {"broom_x": 4.0, "weight": 16, "handle": "CW", "line_tol": 0, "weight_tol": 0},
    {"broom_x": -3.0, "weight": 13, "handle": "CCW", "line_tol": 0, "weight_tol": 0},
    {"broom_x": 2.5, "weight": 22, "handle": "CW", "line_tol": 0, "weight_tol": 1},
    {"broom_x": -4.0, "weight": 15, "handle": "CCW", "line_tol": 0, "weight_tol": 0},
]


class Stop(BaseException):
    """Ends the engine's loop from inside the script (not an Exception, so no handler swallows it)."""


class Script:
    """Watches every message the engine reads and every command it sends, and plays your part."""

    def __init__(self):
        self.client = None
        self.seen: list[dict] = []
        self.sent: list[dict] = []
        self.thrown = 0                 # your deliveries so far (retakes included)
        self.did: set = set()           # one-off steps done
        self.notes: list[str] = []
        self.restart_now = False
        self.done = False
        self.end_results: list[dict] = []
        self.stage = None               # hint / grade sequence on your second stone
        self.ask_state = None

    def attach(self, client: BridgeClient, eng):
        """See every message the engine's loop takes (it reads ahead into its own backlog while the
        AI thinks, so the client's recv alone misses some) and every command it sends."""
        self.client = client
        orig_next, orig_send = eng.next_message, client.send

        def next_message():
            m = orig_next()
            self.seen.append(m)
            self.on(m)
            return m

        def send(cmd, **fields):
            orig_send(cmd, **fields)
            self.sent.append({"cmd": cmd, **fields})
            if cmd == "panel" and fields.get("slot") != "ai" and fields.get("cards"):
                self.on_coach_panel(fields)

        eng.next_message, client.send = next_message, send

    def on_coach_panel(self, panel: dict):
        if self.stage == "hint":
            self.notes.append(f"hint: {len(panel.get('cards') or [])} cards, first “{(panel['cards'][0].get('name') or '')[:40]}”")
            self.stage = "grade"
            self.client.inbox.put({"type": "ui", "action": "lock_call", "controls": self.ask_state["controls"],
                                   "state": self.ask_state})
        elif self.stage == "grade":
            self.notes.append(f"grade: “{(panel.get('title') or '')[:60]}”")
            self.stage = None
            self.client.send("deliver")
            self.thrown += 1

    def throw(self, st: dict):
        call = CALLS[(st["shot"] // 2) % len(CALLS)]
        self.client.send("show_call", **call)
        time.sleep(0.3)
        if st["shot"] // 2 == 1 and "asked" not in self.did:      # your second stone: hint and grade first
            self.did.add("asked")
            self.stage = "state"
            self.client.send("get_state")
            return
        self.client.send("deliver")
        self.thrown += 1

    def on(self, m: dict):
        t = m.get("type")
        st = m.get("state") or {}
        if m.get("replayed"):
            return
        if t == "state" and m.get("reason") == "request" and self.stage == "state":
            self.stage = "hint"
            self.ask_state = st
            self.client.inbox.put({"type": "ui", "action": "hint", "controls": st["controls"], "state": st})
        elif t == "state" and m.get("reason") in ("rock_in_hack", "connected") and st.get("started") \
                and st.get("team_to_throw") == HUMAN and not st.get("rocks_moving") and not st.get("end_complete") \
                and not st.get("r7_pending") and 0 <= st.get("shot", -1) <= 15 \
                and any(s.get("in_hack") for s in st.get("stones", [])):
            self.throw(st)
        elif t == "turn" and st.get("shot", 0) >= 5 and "retake" not in self.did:
            self.did.add("retake")      # the AI has just been asked for its call: take your stone back
            self.client.send("click_button", name="ButtonUndo")
            self.notes.append(f"Undo while the AI thinks about stone {st.get('shot') + 1}")
        elif t == "delivered" and m.get("by") == "human" and m.get("shot", 0) >= 8 and "restart" not in self.did:
            self.did.add("restart")
            self.notes.append(f"engine stopped with your stone {m.get('shot') + 1} on its way")
            self.restart_now = True
            raise Stop()
        elif t == "end_result":
            self.end_results.append(m)
            if "last" not in self.did:
                self.did.add("last")
                time.sleep(0.5)
                self.client.send("click_button", name="ButtonUndo")
                self.notes.append("Undo after the end's last stone")
            else:
                self.done = True
                raise Stop()


def main() -> int:
    S = Path(tempfile.mkdtemp(prefix="curling_e2e_"))      # this run's logs (made here, not at
    # import: every search worker imports this file again)
    app = Path(sys.argv[1])
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 47397
    exe = next((app / "Contents" / "MacOS").iterdir())
    plog = S / "e2e_player.log"
    glog = S / "e2e_game.jsonl"
    for f in (plog, glog):
        if f.exists():
            f.unlink()
    proc = subprocess.Popen([str(exe), "-batchmode", "-logFile", str(plog)],
                            env={**os.environ, "CURLING_BRIDGE_PORT": str(port)},
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    script = Script()
    out = io.StringIO()
    engines = 0
    ok = True
    t0 = time.time()

    def watchdog():                      # never hang: after 6 minutes show what happened and stop
        time.sleep(360)
        sys.stdout = sys.__stdout__
        print("WATCHDOG: the run did not finish in 6 minutes")
        print(out.getvalue()[-3000:])
        print("notes:", "; ".join(script.notes), "| stage:", script.stage, "| done steps:", script.did)
        print("last messages:", [(m.get("type"), m.get("reason"), (m.get("state") or {}).get("shot")) for m in script.seen[-8:]])
        print("RESULT: FAIL (timeout)")
        sys.stdout.flush()
        if proc.poll() is None:
            proc.terminate()
        os._exit(3)

    threading.Thread(target=watchdog, daemon=True).start()
    try:
        while not script.done and engines < 3 and time.time() - t0 < 480:
            client = BridgeClient(port=port, log_path=glog).connect(timeout=120)
            eng = Engine(client, ai_teams=[AI], think_s=1.0, display_delay=0.0, heuristic_teams=[], auto_next_end=False)
            engines += 1
            script.attach(client, eng)
            try:
                with contextlib.redirect_stdout(out):
                    if engines == 1:
                        client.wait_for("hello", timeout=30)
                        eng.configure()
                        client.send("start_game", skills=[[4, 4, 4], [4, 4, 4]])
                        client.send("timescale", value=SPEED)
                    eng.run()
                if not script.done:
                    print("the engine's loop ended by itself")
                    ok = False
                    break
            except Stop:
                pass
            finally:
                try:
                    eng.searcher.close()
                except Exception:
                    pass
                try:
                    client.sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                client.close()
            if script.restart_now:
                script.restart_now = False
                time.sleep(1.0 + 40.0 / SPEED)          # the stone stops while no engine is connected
    except BaseException:
        traceback.print_exc()
        ok = False
    finally:
        try:
            c = BridgeClient(port=port).connect(timeout=10)
            c.send("quit")
            time.sleep(1.0)
            c.sock.shutdown(socket.SHUT_RDWR)
            c.close()
        except Exception:
            pass
        time.sleep(0.5)
        if proc.poll() is None:
            proc.terminate()
    text = out.getvalue()
    print("---- engine output (tail) ----")
    print(text.strip()[-2500:])
    print("---- summary ----")
    types: dict = {}
    for m in script.seen:
        key = m.get("type") + (" (replayed)" if m.get("replayed") else "")
        types[key] = types.get(key, 0) + 1
    cmds: dict = {}
    for c in script.sent:
        cmds[c["cmd"]] = cmds.get(c["cmd"], 0) + 1
    print("messages read:", dict(sorted(types.items())))
    print("commands sent:", dict(sorted(cmds.items())))
    print("notes:", "; ".join(script.notes))
    print("engines started:", engines, "| your deliveries:", script.thrown)
    print("end results:", [(m["end"], m["scores"]) for m in script.end_results])
    errs = [str(m.get("msg")) for m in script.seen if m.get("type") == "error"]
    print("bridge errors:", errs)
    bad_out = [l for l in text.splitlines() if "error" in l.lower() or "Traceback" in l or "exception" in l.lower()]
    print("engine error lines:", bad_out)
    plog_text = plog.read_text(errors="replace") if plog.exists() else ""
    exc = [l for l in plog_text.splitlines() if "Exception" in l and "CurlingBridge" in l]
    print("bridge exceptions in the player log:", len(exc))
    plays = cmds.get("play", 0)
    good = (ok and script.done and engines == 2 and len(script.end_results) == 2 and not exc and not bad_out
            and all("stale" in e for e in errs) and plays >= 8 and script.stage is None and "asked" in script.did)
    print("logs:", S)
    print("RESULT:", "PASS" if good else "FAIL", f"({time.time() - t0:.0f} s, {plays} AI throws)")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())

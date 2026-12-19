"""Drill-session smoke run: the real engine in drill mode against a test copy of the game, headless. First drill: grade a call (L), throw it, retry (R), then the next drill (J).
The drill stats go to a temporary copy, not to data/drills/stats.json.

  .venv/bin/python tools/drill_smoke.py "<path to a copy of the app>" [port]

Use a copy of the app with its own bundle id (build/test/build_test_app.sh builds one from the
current sources) and a free port. Logs go to a new temporary folder, named at the end.
Takes about half a minute. It prints one "skipping stats.json" line: that is this check reading
the drill folder with the stats file redirected, not a fault.
"""
from __future__ import annotations

import contextlib
import io
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine import drills  # noqa: E402
from engine.bridge_client import BridgeClient  # noqa: E402
from engine.server import Engine, start_drills  # noqa: E402

CALL = {"broom_x": -3.0, "weight": 13, "handle": "CCW", "line_tol": 0, "weight_tol": 0}


class Stop(BaseException):
    pass


def main() -> int:
    S = Path(tempfile.mkdtemp(prefix="curling_drill_"))      # this run's logs (made here, not at
    # import: every search worker imports this file again)
    app, port = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 47398
    exe = next((app / "Contents" / "MacOS").iterdir())
    plog = S / "drill_player.log"
    if plog.exists():
        plog.unlink()
    tmp_stats = S / "drill_stats_tmp.json"
    if drills.STATS.exists():
        shutil.copy(drills.STATS, tmp_stats)
    elif tmp_stats.exists():
        tmp_stats.unlink()
    real_stats = drills.STATS
    before = real_stats.read_bytes() if real_stats.exists() else None
    drills.STATS = tmp_stats
    recorded = []
    orig_record = drills.record
    drills.record = lambda *a: (recorded.append(a), orig_record(*a))[1]

    proc = subprocess.Popen([str(exe), "-batchmode", "-logFile", str(plog)],
                            env={**os.environ, "CURLING_BRIDGE_PORT": str(port)},
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    out = io.StringIO()
    steps: list[str] = []
    titles: list[str] = []
    stage = {"s": "first"}
    seen: list[dict] = []
    ok = False

    def watchdog():
        time.sleep(240)
        sys.stdout = sys.__stdout__
        print("WATCHDOG: not finished in 4 minutes; stage", stage["s"], "steps", steps, "titles", titles[-6:])
        print(out.getvalue()[-2500:])
        print("RESULT: FAIL (timeout)")
        sys.stdout.flush()
        if proc.poll() is None:
            proc.terminate()
        os._exit(3)

    threading.Thread(target=watchdog, daemon=True).start()
    client = BridgeClient(port=port, log_path=S / "drill_game.jsonl").connect(timeout=120)
    eng = Engine(client, [], 1.0, 0.0, [], auto_next_end=False, auto_sweep_teams=[], drills=True, drill_set=None)
    orig_next, orig_send = eng.next_message, client.send

    def ui(action: str, st: dict):
        client.inbox.put({"type": "ui", "action": action, "controls": st["controls"], "state": st})

    def send(cmd, **f):
        orig_send(cmd, **f)
        if cmd != "panel" or f.get("slot") == "ai":
            return
        t = f.get("title") or ""
        titles.append(t)
        if t.startswith("Drill 1 of") and stage["s"] == "first":
            steps.append(t)
            stage["s"] = "want_state"
            orig_send("show_call", **CALL)
            time.sleep(0.4)
            orig_send("get_state")
        elif t == "Your call, graded" and stage["s"] == "grading":
            steps.append(f"graded; recorded {[r[:2] for r in recorded]}; buttons {[b['label'] for b in f.get('buttons', [])]}")
            stage["s"] = "thrown"
            orig_send("deliver")
        elif t == "How that throw went" and stage["s"] == "thrown":
            steps.append("feedback after the throw")
            stage["s"] = "retry"
            orig_send("get_state")
        elif t.startswith("Drill 1 of") and stage["s"] == "retried":
            steps.append("retry set the drill up again")
            stage["s"] = "next"
            orig_send("get_state")
        elif t.startswith("Drill 2 of") and stage["s"] == "nexted":
            steps.append(t)
            stage["s"] = "done"
            orig_send("get_state")          # any message wakes the loop, which then stops

    def next_message():
        m = orig_next()
        seen.append(m)
        st = m.get("state") or {}
        if m.get("type") == "state" and m.get("reason") == "request":
            if stage["s"] == "want_state":
                stage["s"] = "grading"
                ui("lock_call", st)
            elif stage["s"] == "retry":
                stage["s"] = "retried"
                ui("retry_drill", st)
            elif stage["s"] == "next":
                stage["s"] = "nexted"
                ui("next_drill", st)
        if stage["s"] == "done":
            raise Stop()
        return m

    eng.next_message, client.send = next_message, send
    try:
        with contextlib.redirect_stdout(out):
            hello = client.wait_for("hello", timeout=30)
            start_drills(client, eng, hello, force=False)
    except Stop:
        ok = True
    except BaseException:
        traceback.print_exc()
    finally:
        try:
            eng.searcher.close()
        except Exception:
            pass
        try:
            orig_send("quit")
        except Exception:
            pass
        time.sleep(1.5)
        client.close()
        if proc.poll() is None:
            proc.terminate()
    text = out.getvalue()
    print("engine output:", text.strip()[-600:])
    print("steps:", *steps, sep="\n  ")
    print("panel titles:", titles)
    errs = [str(m.get("msg")) for m in seen if m.get("type") == "error"]
    print("bridge errors:", errs)
    bad = [l for l in text.splitlines() if "error" in l.lower() or "Traceback" in l]
    ptxt = plog.read_text(errors="replace") if plog.exists() else ""
    exc = sum("Exception" in l and "CurlingBridge" in l for l in ptxt.splitlines())
    after = real_stats.read_bytes() if real_stats.exists() else None
    print("your drill stats file untouched:", before == after)
    good = ok and len(recorded) == 1 and not errs and not bad and exc == 0 and before == after and len(steps) == 5
    print("logs:", S)
    print("RESULT:", "PASS" if good else "FAIL", f"(engine error lines {bad}, bridge exceptions {exc})")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())

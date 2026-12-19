"""Check that pressing the coach overlay's buttons causes no layout error, against a windowed copy of
the game opened in the background.

An overlay button changes what the overlay shows (Hint puts up a panel). Unity lays a GUI pass out
before it runs it, so a change in the middle of a pass asked for a control that was never laid out:
one "ArgumentException: Getting control N's position…" and a skipped frame, when the area under the
buttons was empty. The bridge now runs button actions after the pass.

  .venv/bin/python tools/overlay_click_check.py "<path to a copy of the app>" [port] [--immediate]

--immediate runs the actions mid-pass, as they were before 2026-12-17, to show the error.
Use a copy with its own bundle id and a free port. Takes about half a minute.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.bridge_client import BridgeClient  # noqa: E402

GUI_ERRORS = ("ArgumentException", "InvalidCastException", "GUI Error", "overlay action failed")


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    immediate = "--immediate" in sys.argv
    app = Path(args[0])
    port = int(args[1]) if len(args) > 1 else 47412
    log = Path(os.environ.get("TMPDIR", "/tmp")) / "overlay_click_check_player.log"
    if log.exists():
        log.unlink()
    env = ["--env", f"CURLING_BRIDGE_PORT={port}"] + (["--env", "CURLING_BRIDGE_GUI_IMMEDIATE=1"] if immediate else [])
    subprocess.run(["open", "-g", "-n", *env, str(app), "--args", "-screen-fullscreen", "0",
                    "-screen-width", "1440", "-screen-height", "900", "-logFile", str(log)], check=True)
    client = BridgeClient(port=port).connect(timeout=120)
    try:
        client.wait_for("hello", timeout=30)
        # both teams are the AI's and its turn is left unanswered: THROW is locked and no coach text is
        # up, so the area under the overlay's buttons is empty, which is when the error showed
        client.send("config", ai_teams=[0, 1], display_delay=0.0, auto_next_end=False, match_mode=True,
                    enforce_no_tick=True, auto_sweep_teams=[], drill_mode=False)
        client.send("start_game", skills=[[6, 6, 6], [6, 6, 6]])
        client.wait_for("turn", timeout=90)
        client.send("overlay", collapsed=False, visible=True, scale=1.0)
        time.sleep(1.5)
        for name in ("hint", "lock_call", "hint"):
            client.send("overlay_click", name=name)
            ui = client.wait_for("ui", timeout=15)          # the button's action reached the engine side
            print(f"pressed {name}: the bridge sent ui '{ui.get('action')}'", flush=True)
            time.sleep(1.0)
            client.send("coach", text="")                   # empty the area again for the next press
            time.sleep(0.5)
    finally:
        try:
            client.send("quit")
        except Exception:
            pass
        time.sleep(2.0)
        client.close()
    for pid in subprocess.run(["pgrep", "-f", f"{app.name}/Contents/MacOS"], capture_output=True, text=True).stdout.split():
        subprocess.run(["kill", pid])                        # this copy only, if it is still up
    text = log.read_text(errors="replace") if log.exists() else ""
    counts = {w: text.count(w) for w in GUI_ERRORS}
    total = sum(counts.values())
    mode = "actions mid-pass (old behaviour)" if immediate else "actions after the pass"
    print(f"{mode}: {total} GUI errors in the game's log" + (f" {counts}" if total else ""), flush=True)
    return 0 if total == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Launch / stop the patched Chess On Ice AI app (built by tools/build_app.sh)."""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "build" / "Chess On Ice AI.app"
EXE = APP / "Contents" / "MacOS" / "www.ChessOnIce.ca 4.2"


def display_pixels() -> tuple[int, int]:
    """Main display resolution in pixels (Unity's window size is in pixels, so on a Retina
    screen 1440x900 would show at quarter size)."""
    try:
        out = subprocess.run(["system_profiler", "SPDisplaysDataType"], capture_output=True, text=True,
                             timeout=10).stdout
        import re
        m = re.search(r"Resolution:\s*(\d+)\s*x\s*(\d+)", out)
        if m:
            return int(m.group(1)), int(m.group(2))
    except Exception:
        pass
    return 1440, 900


def launch(headless: bool = True, log_file: Optional[Path] = None,
           width: int | None = None, height: int | None = None) -> subprocess.Popen:
    """Start the game. Headless uses Unity batch mode (no window; physics still runs).
    Windowed: about 90% of the main display unless width/height are given."""
    if not EXE.exists():
        raise FileNotFoundError(f"{EXE} not found: run tools/build_app.sh first")
    args = [str(EXE)]
    if headless:
        args += ["-batchmode"]
    else:
        if width is None or height is None:
            pw, ph = display_pixels()
            width, height = int(pw * 0.78), int(ph * 0.84)
        args += ["-screen-fullscreen", "0", "-screen-width", str(width), "-screen-height", str(height)]
    if log_file is not None:
        args += ["-logFile", str(log_file)]
    # Own session: Ctrl-C in the engine's terminal (or restarting the engine) must not take the
    # game window, and the game in progress, down with it.
    return subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=not headless)


def running() -> bool:
    """Is a copy of the patched game already open? (Then the engine just reconnects to it.)"""
    try:
        r = subprocess.run(["pgrep", "-f", str(EXE)], capture_output=True, text=True, timeout=5)
        return bool(r.stdout.strip())
    except Exception:
        return False


def stop(proc: subprocess.Popen, timeout: float = 10.0) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()

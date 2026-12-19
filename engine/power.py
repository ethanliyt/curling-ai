"""Long local runs (engine/match.py, engine/ablation.py) pause while this Mac runs on battery and carry
on once it is plugged in again."""
from __future__ import annotations

import subprocess
import time


def on_ac_power() -> bool:
    """True when plugged in, or when the power source can't be read (pmset missing: not a Mac)."""
    try:
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return True
    return "Now drawing from" not in out or "'AC Power'" in out


def wait_for_ac(poll_s: float = 30.0) -> float:
    """Return at once when plugged in; otherwise wait until it is. Returns the seconds spent paused."""
    if on_ac_power():
        return 0.0
    t0 = time.time()
    print(f"{time.strftime('%H:%M')} on battery: paused until this Mac is plugged in", flush=True)
    while not on_ac_power():
        time.sleep(poll_s)
    paused = time.time() - t0
    print(f"{time.strftime('%H:%M')} plugged in: carrying on (paused {paused / 60:.0f} min)", flush=True)
    return paused

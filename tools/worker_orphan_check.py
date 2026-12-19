"""Do the search workers exit when the engine process is killed? Starts a child that opens a Searcher
and runs one small search (so the workers exist), kills the child hard, and counts its workers.

  .venv/bin/python tools/worker_orphan_check.py

Needs no game. Takes a few seconds.
"""
import os, signal, subprocess, sys, time
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
child_code = r'''
import sys, time
sys.path.insert(0, sys.argv[1])
import numpy as np
from engine.search import Searcher
if __name__ == "__main__":
    s = Searcher(workers=3)
    futs = [s.pool.submit(int, 1) for _ in range(6)]      # make the workers start
    [f.result() for f in futs]
    print("ready", flush=True)
    time.sleep(120)
'''
child = subprocess.Popen([sys.executable, "-c", child_code, ROOT], stdout=subprocess.PIPE, text=True)
line = child.stdout.readline().strip()
def workers():
    out = subprocess.run(["ps", "-axo", "pid,ppid,command"], capture_output=True, text=True).stdout.splitlines()
    return [l for l in out if "multiprocessing.spawn" in l and (f" {child.pid} " in l[:16] or " 1 " in l[:16])]
before = [l for l in workers() if f" {child.pid} " in l[:16]]
pids = [int(l.split()[0]) for l in before]
print("child", line, "| workers:", len(pids))
os.kill(child.pid, signal.SIGKILL)
child.wait()
t0 = time.time()
left = pids
while time.time() - t0 < 12:
    left = [p for p in pids if subprocess.run(["ps", "-p", str(p)], capture_output=True).returncode == 0]
    if not left:
        break
    time.sleep(0.5)
print(f"after killing the engine: {len(left)} of {len(pids)} workers still running after {time.time() - t0:.1f} s")
for p in left:                   # this check's own workers only
    os.kill(p, signal.SIGKILL)
print("PASS" if pids and not left else "FAIL")

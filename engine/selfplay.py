"""M5 data generation: positions at shot s with search targets (backward induction).

  python -m engine.selfplay --stage 15 --n 2000 --workers 8 --models models/ --out data/m5/s15_part0.npz

For each sample:
  1. random setting: ice preset, both teams' skills, hammer, game situation (ends done, score);
  2. reach a realistic position at shot s by playing shots 0..s-1 with the heuristic rollout
     policy mixed with random library calls (exploration);
  3. target = end-result distribution (hammer team's view, k = -8..8) under the best call:
     every candidate call is simulated under the thrower's execution error and scored with the
     shot s+1 model (exact score when s = 15); the top 3 are re-evaluated with fresh samples
     (no winner's-curse bias) and the best one's distribution is kept.
"""
from __future__ import annotations

import argparse
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .noise import Skill
from .paths import PathTable
from .physics import Ice, Position, make_params
from .rules import signed_score, thrower
from .search import N_SWEEP_DRAWS, execute, policy
from .shots import generate
from .valuenet import ModelSet
from .wp import KMAX, WinProb

# curl 3.5 / 4.5 / 5.5 ft x hog-to-hog 13.5 / 15.0 s, split 3.7 s backline-to-hog
ICE_PRESETS = [(14, 15, 34, 0), (18, 15, 34, 0), (22, 15, 34, 0),
               (14, 30, 34, 0), (18, 30, 34, 0), (22, 30, 34, 0)]
ENDS_DONE_P = np.array([1, 1, 1, 1, 1.2, 1.3, 1.5, 2.0, 0.5])   # end index 0..7, 8 = extra end
ENDS_DONE_P = ENDS_DONE_P / ENDS_DONE_P.sum()

_W: dict = {}


def _init(models_dir: str | None, seed: int):
    _W["models"] = ModelSet(Path(models_dir)) if models_dir else ModelSet(None)
    _W["pts"] = {}
    _W["seed"] = seed


def _pt(ice: Ice) -> PathTable:
    key = (ice.curl_idx, ice.hoghog_idx, ice.split_idx, ice.split_type)
    if key not in _W["pts"]:
        _W["pts"][key] = PathTable(make_params(ice), stride=4)
    return _W["pts"][key]


def random_skill(rng) -> Skill:
    base = int(rng.integers(1, 8))
    j = lambda: int(np.clip(base + rng.integers(-1, 2), 0, 8))   # noqa: E731
    return Skill(j(), j(), j())


def random_setting(rng):
    ice = Ice(*ICE_PRESETS[int(rng.integers(len(ICE_PRESETS)))])
    skills = (random_skill(rng), random_skill(rng))
    hammer = int(rng.integers(2))
    ends_done = int(rng.choice(9, p=ENDS_DONE_P))
    diff_h = 0 if ends_done == 8 else int(np.clip(round(rng.normal(0.0, 2.0)), -5, 5))
    sm = (skills[0].line + skills[0].weight + skills[1].line + skills[1].weight) / 4.0
    u_h = WinProb(skill_mean=sm).end_value_vector(hammer, ends_done, diff_h, hammer)
    return ice, skills, hammer, ends_done, diff_h, u_h


def reach(pt, params, skills, hammer, s, rng, explore=0.35):
    p = Position()
    pos, alive = p.pos.copy(), p.alive.copy()
    for t in range(s):
        if rng.random() < explore:
            cands = generate(pt, pos, alive, t, hammer, thrower(t, hammer))
            call = cands[int(rng.integers(len(cands)))] if cands else policy(pt, pos, alive, t, hammer)
        else:
            call = policy(pt, pos, alive, t, hammer)
        z = rng.standard_normal(2 + N_SWEEP_DRAWS)
        pos, alive, _ = execute(pt, params, pos, alive, t, hammer, call, skills[thrower(t, hammer)], z)
    return pos, alive


def subsample(cands, n, rng):
    if len(cands) <= n:
        return cands
    groups: dict[str, list] = {}
    for c in cands:     # simulation-found calls (doubles, rolls to cover, raises to a spot...) apart
        groups.setdefault(("scan:" if "combo" in (c.meta or {}) else "") + c.kind, []).append(c)
    quota = {"draw": 12, "guard": 6, "freeze": 5, "come-around": 4, "hit": 9, "peel": 3, "tap": 3,
             "raise": 3, "throwaway": 1}
    out = []
    for kind, lst in groups.items():
        q = min(len(lst), quota.get(kind, 2))
        idx = rng.choice(len(lst), size=q, replace=False)
        out += [lst[i] for i in idx]
    out.sort(key=lambda c: "combo" not in (c.meta or {}))   # keep the few scan calls when trimming
    return out[:n] if len(out) > n else out


def evaluate(pt, params, models, pos, alive, s, hammer, skills, ice, u_h, call, n, seed):
    team = thrower(s, hammer)
    rr = np.random.default_rng(seed)
    z = rr.standard_normal((n, 2 + N_SWEEP_DRAWS))
    lp = np.zeros((n, 16, 2))
    la = np.zeros((n, 16), dtype=bool)
    for j in range(n):
        lp[j], la[j], _ = execute(pt, params, pos, alive, s, hammer, call, skills[team], z[j])
    if s == 15:
        dist = np.zeros(2 * KMAX + 1)
        for j in range(n):
            k = signed_score(lp[j], la[j], hammer)
            dist[max(-KMAX, min(KMAX, k)) + KMAX] += 1.0 / n
        return dist
    sh = skills[hammer]
    sn = skills[1 - hammer]
    d = models.end_distribution(s + 1, lp, la, hammer, (sh.line, sh.weight, sh.sweep),
                                (sn.line, sn.weight, sn.sweep),
                                (ice.curl_idx, ice.hoghog_idx, ice.split_idx, ice.split_type), u_h)
    return d.mean(axis=0)


def one_sample(s: int, rng, k1=6, k2=24, max_cands=40):
    models = _W["models"]
    ice, skills, hammer, ends_done, diff_h, u_h = random_setting(rng)
    pt = _pt(ice)
    params = make_params(ice, (skills[0].sweeper_strength, skills[1].sweeper_strength))
    pos, alive = reach(pt, params, skills, hammer, s, rng)
    team = thrower(s, hammer)
    try:   # same vocabulary as the live search, doubles/triples/runbacks included
        cands = generate(pt, pos, alive, s, hammer, team, combos=True)
    except Exception:
        cands = generate(pt, pos, alive, s, hammer, team)
    cands = subsample(cands, max_cands, rng)
    sign = 1.0 if team == hammer else -1.0
    base = int(rng.integers(1 << 30))
    scored = []
    for i, c in enumerate(cands):
        d = evaluate(pt, params, models, pos, alive, s, hammer, skills, ice, u_h, c, k1, base + i)
        scored.append((sign * float(d @ u_h), i))
    scored.sort(reverse=True)
    best_d, best_v = None, -1e9
    for _, i in scored[:3]:
        d = evaluate(pt, params, models, pos, alive, s, hammer, skills, ice, u_h, cands[i], k2, base + 7919 * (i + 1))
        v = sign * float(d @ u_h)
        if v > best_v:
            best_v, best_d = v, d
    sh, sn = skills[hammer], skills[1 - hammer]
    return {
        "pos": pos.astype(np.float32), "alive": alive.copy(), "hammer": hammer, "shot": s,
        "skills": np.array([sh.line, sh.weight, sh.sweep, sn.line, sn.weight, sn.sweep], dtype=np.int8),
        "ice": np.array([ice.curl_idx, ice.hoghog_idx, ice.split_idx, ice.split_type], dtype=np.int16),
        "u": u_h.astype(np.float32), "target": best_d.astype(np.float32),
    }


def _task(args):
    s, count, seed = args
    rng = np.random.default_rng(seed)
    return [one_sample(s, rng) for _ in range(count)]


def generate_stage(s: int, n: int, workers: int, models_dir: str | None, seed: int):
    chunks = max(1, workers * 4)
    per = [n // chunks + (1 if i < n % chunks else 0) for i in range(chunks)]
    # compile the numba kernels once here so forked workers inherit them (no per-worker JIT)
    PathTable(make_params(Ice(*ICE_PRESETS[0])), stride=4)
    ctx = get_context("fork" if os.name != "nt" else "spawn")
    with ctx.Pool(workers, initializer=_init, initargs=(models_dir, seed)) as pool:
        out = []
        for part in pool.imap_unordered(_task, [(s, c, seed * 100_003 + i) for i, c in enumerate(per) if c]):
            out += part
    keys = out[0].keys()
    return {k: np.stack([np.asarray(r[k]) for r in out]) for k in keys}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--models", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.stage < 15:
        ms = ModelSet(Path(a.models)) if a.models else ModelSet(None)
        if not ms.has(a.stage + 1):
            raise SystemExit(f"stage {a.stage} needs the model for shot {a.stage + 1} in {a.models}")
    t0 = time.time()
    data = generate_stage(a.stage, a.n, a.workers, a.models, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **data)
    print(f"stage {a.stage}: {len(data['shot'])} samples in {time.time() - t0:.0f}s -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

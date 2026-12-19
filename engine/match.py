"""Full games in the replica between engine settings: strength checks and win-chance calibration.

  .venv/bin/python -m engine.match run [--out data/headtohead/<name>] [--pairs-v1 16] [--selfplay 40] [--pairs-old 30]
  .venv/bin/python -m engine.match report data/headtohead/<name>

Engines (ENGINES below):
  new     the live AI's settings when the run starts (meta.json "new"; since 2026-12-13 value models + miss
          side + reply lookahead on stone 15; on 2026-12-12 also the near-tie rule and the lookahead on 13-15)
  models  value models only (the live AI before 2026-12-12)
  v1      rollouts + the hand-set win table (engine v1, before the value models)

Experiments, interleaved so partial results are balanced:
  new vs v1      do the trained models beat the plain simulation method? (paired games)
  new vs new     calibration: when the AI says its win chance is 70%, does it win about 70%?
  new vs models  do the 2026-12-12 refinements help? (paired games; small effects need many games)

A pair is two games on the same random throws (the same draws for every end and stone), with the
engines swapping colours. Blue (team 1) has the hammer in end 1, as in your games. Both teams at your
skill and ice (from your latest game). Each finished game is appended to games.jsonl, so a run can be
stopped and resumed; `report` writes report.md next to it. The run pauses while the Mac is on battery.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import traceback
from pathlib import Path

import numpy as np

from .game_process import ROOT
from .noise import Skill
from .physics import Ice, Position
from .power import wait_for_ac
from .rules import signed_score, thrower
from .search import N_SWEEP_DRAWS, Searcher, Situation, execute

ENGINES = {
    "new": {},
    "models": {"miss_side": False, "lookahead": False, "near_tie": False},
    "v1": {"use_models": False, "miss_side": False, "lookahead": False, "near_tie": False},
}
OUT_DEFAULT = ROOT / "data" / "headtohead"
LEGACY_NEW = "value models, miss side, reply lookahead on stones 13–15, near-tie rule"   # runs before 2026-12-13


def live_settings() -> str:
    """The live AI's refinements (Searcher's defaults), for the report."""
    import inspect

    from .search import lookahead_stones
    p = inspect.signature(Searcher.__init__).parameters
    parts = ["value models"]
    if p["miss_side"].default:
        parts.append("miss side")
    if p["lookahead"].default:
        parts.append(f"reply lookahead on {lookahead_stones()}")
    if p["near_tie"].default:
        parts.append("near-tie rule")
    return ", ".join(parts)


def play_game(engines: dict[int, Searcher], seed: int, skills: tuple, ice: Ice, think: float, label: str = "") -> dict:
    """One game of up to 8 ends plus one extra end (then a tie, as in Chess On Ice). Returns the
    result for team 0, the end scores and every decision (thrower, its predicted win chance...)."""
    score = [0, 0]
    hammer = 1
    ends, decisions = [], []
    end = 0
    t0 = time.time()
    paused = 0.0
    while True:
        p = Position()
        pos, alive = p.pos.copy(), p.alive.copy()
        for shot in range(16):
            paused += wait_for_ac()
            team = thrower(shot, hammer)
            srch = engines[team]
            sit = Situation(pos, alive, shot, hammer, end, (score[0], score[1]), skills, ice)
            best = srch.choose(sit, budget_s=think, top=1)[0]
            decisions.append({"end": end, "shot": shot, "team": team, "hammer": hammer, "diff0": score[0] - score[1],
                              "wp": round(best.wp, 4), "make": round(best.make, 3), "kind": best.call.kind,
                              "name": best.call.name, "tol": [int(best.call.line_tol), int(best.call.weight_tol)],
                              "depth": best.depth, "tie": bool(best.tie_note), "miss_gain": round(best.miss_gain, 4)})
            z = np.random.default_rng([seed, end, shot]).standard_normal(2 + N_SWEEP_DRAWS)
            pos, alive, _ = execute(srch.path_table(sit), sit.params(), pos, alive, shot, hammer, best.call,
                                    skills[team], z)
        k = int(signed_score(pos, alive, 0))           # + team 0 scored, - team 1
        ends.append({"end": end, "hammer": hammer, "k0": k})
        if k > 0:
            score[0] += k
            hammer = 1
        elif k < 0:
            score[1] += -k
            hammer = 0
        end += 1
        print(f"    {label} end {end}: {k:+d} -> {score[0]}-{score[1]} ({time.time() - t0 - paused:.0f}s)", flush=True)
        if (end >= 8 and score[0] != score[1]) or end >= 9:
            break
    result0 = 1.0 if score[0] > score[1] else 0.0 if score[0] < score[1] else 0.5
    return {"score": score, "result0": result0, "ends": ends, "decisions": decisions,
            "secs": round(time.time() - t0 - paused, 1)}


def schedule(pairs_v1: int, selfplay: int, pairs_old: int) -> list[dict]:
    """Interleaved game list: each round has a new-vs-models pair, a self-play game and (while they
    last) a new-vs-v1 pair. Game ids are stable, so a resumed run skips what is done."""
    out, i = [], 0
    while i < max(pairs_v1, selfplay, pairs_old):
        if i < pairs_old:
            for sw in (0, 1):
                out.append({"id": f"old-{i:03d}-{sw}", "exp": "new vs models", "seed": 1000 + i,
                            "team0": ("new", "models")[sw], "team1": ("models", "new")[sw]})
        if i < selfplay:
            out.append({"id": f"self-{i:03d}", "exp": "new vs new", "seed": 5000 + i, "team0": "new", "team1": "new"})
        if i < pairs_v1:
            for sw in (0, 1):
                out.append({"id": f"v1-{i:03d}-{sw}", "exp": "new vs v1", "seed": 9000 + i,
                            "team0": ("new", "v1")[sw], "team1": ("v1", "new")[sw]})
        i += 1
    return out


def run(out: Path, pairs_v1: int, selfplay: int, pairs_old: int, think: float, workers: int,
        skill: tuple | None, ice_idx: list | None, doc: Path | None = None) -> None:
    from .drills import latest_settings
    sk0, ice0 = latest_settings()
    sk = Skill(*(skill or sk0))
    ice = Ice(*(ice_idx or ice0))
    out.mkdir(parents=True, exist_ok=True)
    games_file = out / "games.jsonl"
    done = set()
    if games_file.exists():
        for line in games_file.read_text().splitlines():
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                pass
    meta = {"skill": [sk.line, sk.weight, sk.sweep], "ice": [ice.curl_idx, ice.hoghog_idx, ice.split_idx, ice.split_type],
            "think": think, "new": live_settings(), "started": time.strftime("%Y-%m-%d %H:%M")}
    if (out / "meta.json").exists():                 # a resumed run keeps its start time
        meta["started"] = json.loads((out / "meta.json").read_text()).get("started", meta["started"])
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    todo = [g for g in schedule(pairs_v1, selfplay, pairs_old) if g["id"] not in done]
    print(f"{len(done)} games done, {len(todo)} to play; skill {meta['skill']}, ice {meta['ice']}", flush=True)
    searchers: dict[str, Searcher] = {}
    try:
        for g in todo:
            for name in (g["team0"], g["team1"]):
                if name not in searchers:
                    searchers[name] = Searcher(workers=workers, **ENGINES[name])
            print(f"game {g['id']} ({g['exp']}): Yellow {g['team0']}, Blue {g['team1']}", flush=True)
            try:
                res = play_game({0: searchers[g["team0"]], 1: searchers[g["team1"]]}, g["seed"], (sk, sk), ice,
                                think, g["id"])
            except Exception:
                traceback.print_exc()
                continue
            rec = {**g, **res}
            with games_file.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"  -> {res['score'][0]}-{res['score'][1]} in {res['secs']:.0f}s", flush=True)
            text = report(out, quiet=True)
            if doc is not None:
                doc.write_text(text)
    finally:
        for s in searchers.values():
            s.close()
    text = report(out)
    if doc is not None:
        doc.write_text(text)


# ---------------------------------------------------------------- report

def _load(out: Path) -> list[dict]:
    f = out / "games.jsonl"
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


def _t95(n: int) -> float:
    """Two-sided 95% t value for the mean of n samples."""
    from scipy import stats
    return float(stats.t.ppf(0.975, n - 1)) if n >= 2 else float("nan")


def _strength(games: list[dict], exp: str, a: str) -> dict | None:
    """Score rate and points per game of engine `a` over the experiment's games. Their standard errors
    come from the pairs (the two games of a pair share their throws, so they are not independent)."""
    gs = [g for g in games if g["exp"] == exp]
    if not gs:
        return None
    pts = lambda g: g["result0"] if g["team0"] == a else 1.0 - g["result0"]                     # noqa: E731
    mar = lambda g: (g["score"][0] - g["score"][1]) * (1 if g["team0"] == a else -1)           # noqa: E731
    pairs: dict[str, list] = {}
    for g in gs:
        pairs.setdefault(g["id"].rsplit("-", 1)[0], []).append(g)
    full = [v for v in pairs.values() if len(v) == 2]
    n = len(full)
    sem = lambda f: float(np.std([np.mean([f(g) for g in v]) for v in full], ddof=1) / math.sqrt(n)) \
        if n >= 2 else float("nan")                                                            # noqa: E731
    rate = float(np.mean([pts(g) for g in gs]))
    elo = 400 * math.log10(rate / (1 - rate)) if 0 < rate < 1 else float("inf") * (1 if rate >= 1 else -1)
    return {"games": len(gs), "pairs": n, "rate": rate, "se": sem(pts), "elo": elo,
            "margin": float(np.mean([mar(g) for g in gs])), "margin_se": sem(mar), "t": _t95(n)}


def _calibration(games: list[dict], exps: tuple, engine: str | None = None, boot: int = 1000) -> dict | None:
    """Each decision's predicted win chance for the thrower vs whether the thrower won the game; with
    `engine`, only that engine's own decisions. The decisions within one game are not independent, so
    each bin's 95% range comes from resampling whole games."""
    per = []
    for g in games:
        if g["exp"] not in exps:
            continue
        xs, ys = [], []
        for d in g["decisions"]:
            if engine is not None and (g["team0"] if d["team"] == 0 else g["team1"]) != engine:
                continue
            xs.append(d["wp"])
            ys.append(g["result0"] if d["team"] == 0 else 1.0 - g["result0"])
        if xs:
            per.append((np.array(xs), np.array(ys)))
    if not per:
        return None
    edges = np.round(np.linspace(0, 1, 11), 6)       # so a 30% prediction lands in the 30–40% bin

    def binned(idx):
        x = np.concatenate([per[i][0] for i in idx])
        y = np.concatenate([per[i][1] for i in idx])
        out = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (x >= lo) & ((x < hi) if hi < 1 else (x <= hi))
            out.append((int(m.sum()), float(x[m].mean()) if m.any() else np.nan, float(y[m].mean()) if m.any() else np.nan))
        return x, y, out

    x, y, b0 = binned(range(len(per)))
    rng = np.random.default_rng(0)
    won = np.array([[o for _, _, o in binned(rng.integers(0, len(per), len(per)))[2]] for _ in range(boot)]) \
        if boot else np.full((1, len(b0)), np.nan)
    bins = []
    for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        n, px, py = b0[k]
        if n:
            col = won[:, k][~np.isnan(won[:, k])]
            r = (float(np.percentile(col, 2.5)), float(np.percentile(col, 97.5))) if len(col) else (np.nan, np.nan)
            bins.append((lo, hi, n, px, py, *r))
    return {"n": len(x), "games": len(per), "bins": bins, "brier": float(np.mean((x - y) ** 2)),
            "brier_coin": float(np.mean((0.5 - y) ** 2)), "mean_pred": float(x.mean()), "mean_obs": float(y.mean())}


def report(out: Path, quiet: bool = False) -> str:
    games = _load(out)
    meta = json.loads((out / "meta.json").read_text()) if (out / "meta.json").exists() else {}
    lines = [f"# Head-to-head and calibration ({out.name})", "",
             f"Full games in the physics replica (`engine/match.py`): **new** = the live AI when the run started "
             f"({meta.get('new', LEGACY_NEW)}), **models** = value models only (the AI before 2026-12-12), **v1** = "
             "rollouts and the hand-set win table. Pairs are played on the same throws with colours swapped.", "",
             f"Skill {meta.get('skill')} for both teams, ice {meta.get('ice')}, {meta.get('think')} s per decision. "
             f"{len(games)} games so far (started {meta.get('started')}).", ""]
    lines += ["## Strength", "", "| Match | Games (pairs) | Score of the first engine (95% range) | Elo | "
              "Points per game (95% range) |", "|---|---|---|---|---|"]
    for exp, a in (("new vs v1", "new"), ("new vs models", "new")):
        s = _strength(games, exp, a)
        if s:
            if math.isnan(s["se"]):
                rng = mrng = ""
            else:
                lo, hi = s["rate"] - s["t"] * s["se"], s["rate"] + s["t"] * s["se"]
                rng = f" ({100 * max(0, lo):.0f}–{100 * min(1, hi):.0f}%)"
                mrng = f" ({s['margin'] - s['t'] * s['margin_se']:+.1f} to {s['margin'] + s['t'] * s['margin_se']:+.1f})"
            lines.append(f"| {exp} | {s['games']} ({s['pairs']}) | {100 * s['rate']:.0f}%{rng} | "
                         f"{s['elo']:+.0f} | {s['margin']:+.2f}{mrng} |")
    lines += ["", "A score range above 50%, or a points range above 0, means the first engine is stronger with "
              "about 95% confidence. Points per game is the more sensitive of the two: a 1-point edge does not "
              "always change who wins."]
    c = _calibration(games, ("new vs new",))
    if c:
        lines += ["", "## Calibration: self-play (new vs new)", "",
                  "Each decision's predicted win chance for the team throwing, against whether that team won. These "
                  "are the numbers the coach shows.", "",
                  f"{c['n']} decisions in {c['games']} games. Brier score {c['brier']:.3f} (a coin flip: "
                  f"{c['brier_coin']:.3f}); average predicted {100 * c['mean_pred']:.1f}%, won {100 * c['mean_obs']:.1f}%.",
                  "", "| Predicted win chance | Decisions | Average predicted | Actually won (95% range) |",
                  "|---|---|---|---|"]
        for lo, hi, n, px, py, ylo, yhi in c["bins"]:
            lines.append(f"| {100 * lo:.0f}–{100 * hi:.0f}% | {n} | {100 * px:.0f}% | {100 * py:.0f}% "
                         f"({100 * ylo:.0f}–{100 * yhi:.0f}%) |")
    cn, cm = (_calibration(games, ("new vs models",), engine=e) for e in ("new", "models"))
    if cn and cm:
        lines += ["", "## Each engine's own numbers in new vs models games", "",
                  f"Brier score: new {cn['brier']:.3f} on {cn['n']} decisions, models {cm['brier']:.3f} on "
                  f"{cm['n']} decisions, in {cn['games']} games. Each engine predicts as if its opponent played like "
                  "itself, so a stronger engine wins more often than it predicts and a weaker one less.", "",
                  "| Predicted win chance | new: decisions | new: predicted → won (95% range) | models: decisions | "
                  "models: predicted → won (95% range) |", "|---|---|---|---|---|"]
        bn = {b[0]: b for b in cn["bins"]}
        bm = {b[0]: b for b in cm["bins"]}
        cell = lambda b: (f"{b[2]} | {100 * b[3]:.0f}% → {100 * b[4]:.0f}% ({100 * b[5]:.0f}–{100 * b[6]:.0f}%)"  # noqa: E731
                          if b else "0 | –")
        for lo in sorted(set(bn) | set(bm)):
            lines.append(f"| {100 * lo:.0f}–{100 * lo + 10:.0f}% | {cell(bn.get(lo))} | {cell(bm.get(lo))} |")
    lines += ["", "Ranges: strength from the pairs (t interval), calibration from resampling whole games, since "
              "the decisions within one game are not independent."]
    text = "\n".join(lines) + "\n"
    (out / "report.md").write_text(text)
    if not quiet:
        print(text)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", type=Path, default=OUT_DEFAULT / time.strftime("run_%Y%m%d"))
    r.add_argument("--pairs-v1", type=int, default=16)
    r.add_argument("--selfplay", type=int, default=40)
    r.add_argument("--pairs-old", type=int, default=30)
    r.add_argument("--think", type=float, default=8.0)
    r.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    r.add_argument("--skill", default="", help="line,weight,sweep for both teams (default: yours)")
    r.add_argument("--ice", default="", help="curl,hoghog,split,type indices (default: your latest game's)")
    r.add_argument("--doc", type=Path, default=None, help="also write the report here after every game")
    p = sub.add_parser("report")
    p.add_argument("out", type=Path)
    p.add_argument("--doc", type=Path, default=None, help="also write the report here")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.out, a.pairs_v1, a.selfplay, a.pairs_old, a.think, a.workers,
            tuple(int(x) for x in a.skill.split(",")) if a.skill else None,
            [int(x) for x in a.ice.split(",")] if a.ice else None, a.doc)
    else:
        text = report(a.out)
        if a.doc is not None:
            a.doc.write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Per-decision test of the 2026-12-12 refinements: miss side, reply lookahead, near-tie rule.

  .venv/bin/python -m engine.ablation run [--out data/ablation/<name>] [--games 12] [--hours 3] [--doc docs/REFINEMENTS.md]
  .venv/bin/python -m engine.ablation report data/ablation/<name> [--doc docs/REFINEMENTS.md]

Whole games can't see effects this small: 60 games of the AI with the refinements against the AI
before them came out +0.8 points a game, anywhere from -0.8 to +2.5 (docs/HEADTOHEAD.md). Here the AI
with all three plays itself at your skill and ice, and at every decision the same position is also searched
with the refinements off, and with each one switched on alone. Whenever that changes the call, every
call picked is scored again on 1024 new throws, the same throws for each, so their difference is
precise; on the lookahead's stones the rescoring allows for the opponent's best reply, searched with 4x the
throws and a stronger reply search than the live lookahead uses. That difference is what the
refinement gains or costs at that decision; summed over a game's decisions it is, to first order, the
change in the chance of winning. The run pauses while the Mac is on battery (engine/power.py).

Variants (each one's first call):
  base   no refinements (the AI before 2026-12-12)
  miss   + miss side
  look   + reply lookahead (search.LOOKAHEAD_SHOTS only, stone 15 since 2026-12-13; stones 13-15 in the
         first run; elsewhere the same as base)
  tie    + near-tie rule
  new    all three (the live AI on 2026-12-12; the games follow its calls)
"""
from __future__ import annotations

import argparse
import json
import math
import time
import traceback
from pathlib import Path

import numpy as np

from .game_process import ROOT
from .noise import NormalSampler, Skill
from .physics import Ice, Position
from .power import wait_for_ac
from .rules import signed_score, thrower
from .search import (LOOKAHEAD_N, LOOKAHEAD_SHOTS, N_SWEEP_DRAWS, REPLY_STAGES, Scored, Searcher, Situation,
                     _reply_task, execute, lookahead_stones, near_tie_pick)

VARIANTS = ("base", "miss", "look", "tie", "new")
REFINEMENTS = ("miss", "look", "tie", "new")
LABELS = {"miss": "Miss side", "look": "Reply lookahead", "tie": "Near-tie rule", "new": "All three together"}
JUDGE_N = 1024                                   # one-shot throws per call
JUDGE_REPLY_N = 48                               # throws whose reply is searched (live: 12)
JUDGE_REPLY_STAGES = ((None, 4), (32, 16), (8, 64))   # live: ((None, 2), (24, 8), (6, 32))
JUDGE_SEED = 31                                  # the search uses 7 (shared), 17 (fresh) and 23 (replies)
OUT_DEFAULT = ROOT / "data" / "ablation"
assert JUDGE_REPLY_N > LOOKAHEAD_N
# the reply search draws its throws from search._reply_samples(), which holds this many
assert max(n for _, n in JUDGE_REPLY_STAGES) <= max(64, max(n for _, n in REPLY_STAGES))


def call_key(call) -> tuple:
    return (call.name, round(float(call.broom_x), 4), int(call.weight), bool(call.cw), int(call.line_tol),
            int(call.weight_tol))


def _search(srch: Searcher, sit: Situation, miss: bool, look: bool) -> list[Scored]:
    srch.miss_side, srch.lookahead, srch.near_tie = miss, look, False
    return srch.choose(sit, budget_s=120.0, top=10)


def two_ply_possible(srch: Searcher, sit: Situation) -> bool:
    saved = srch.lookahead
    srch.lookahead = True
    try:
        return srch.can_look_ahead(sit)
    finally:
        srch.lookahead = saved


def variant_lists(srch: Searcher, sit: Situation, fast: bool = True) -> dict[str, list[Scored]]:
    """Each variant's ranked calls. The near-tie rule only reorders a finished list, so it is applied
    here exactly as Searcher.choose applies it. `fast`: the miss-side search is the plain search plus
    a screen of other miss sides on the same throws, so when it keeps none it *is* the plain search,
    and the lookahead search with the miss side is then the plain lookahead search: one search instead
    of two most of the time, two instead of four on stones 13-15."""
    miss = _search(srch, sit, True, False)
    kept = not fast or any(s.miss_gain > 0 for s in miss)
    base = _search(srch, sit, False, False) if kept else miss
    if two_ply_possible(srch, sit):
        look = _search(srch, sit, False, True)
        both = _search(srch, sit, True, True) if kept else look
    else:
        look, both = base, miss
    out = {"base": base, "miss": miss, "look": look, "both": both}
    out["tie"] = near_tie_pick(list(base))
    out["new"] = near_tie_pick(list(both))
    return out


class Judge:
    """Scores calls on JUDGE_N throws no search has seen (two-ply on stones 13-15)."""

    def __init__(self, srch: Searcher):
        self.srch = srch
        self.sampler = NormalSampler(dims=2 + N_SWEEP_DRAWS, seed=JUDGE_SEED)

    def __call__(self, sit: Situation, calls: list) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, int]:
        """(value per call for the thrower, per-throw one-shot values, per-throw reply corrections or
        None, depth)."""
        V, *_ = self.srch.evaluate(sit, calls, JUDGE_N, sampler=self.sampler)
        one = V.mean(axis=1)
        if not two_ply_possible(self.srch, sit):
            return one, V, None, 1
        C = self._reply_corrections(sit, calls)
        return one + C.mean(axis=1), V, C, 2

    def _reply_corrections(self, sit: Situation, calls: list) -> np.ndarray:
        """Like Searcher.two_ply: for each of the first JUDGE_REPLY_N throws, the value after the
        opponent's best reply minus the one-shot value of the same outcome."""
        srch = self.srch
        params = sit.params()
        pkey = tuple(np.round(params, 6))
        u0 = srch.win_table(sit).end_value_vector(0, sit.end, sit.score[0] - sit.score[1], sit.hammer)
        z = self.sampler.get(JUDGE_N)[:JUDGE_REPLY_N]
        mkey = srch.models_key()
        chunk = max(1, int(math.ceil(len(calls) * JUDGE_REPLY_N / (srch.workers * 3))))
        futs = []
        for ci, call in enumerate(calls):
            for a in range(0, JUDGE_REPLY_N, chunk):
                args = (sit.ice, pkey, params, sit.pos, sit.alive, sit.shot, sit.hammer, sit.skills, call,
                        z[a:a + chunk], u0, mkey, JUDGE_REPLY_STAGES)
                futs.append((ci, a, srch.pool.submit(_reply_task, args)))
        out = np.zeros((len(calls), JUDGE_REPLY_N))
        for ci, a, f in futs:
            v, _ = f.result()
            out[ci, a:a + len(v)] = v[:, 1] - v[:, 0]
        return out


def _wp_of(lst: list[Scored], call) -> float | None:
    """The call's value in a ranked list, if it was valued like the list's first call."""
    k = call_key(call)
    for s in lst:
        if call_key(s.call) == k and s.n == lst[0].n and s.depth == lst[0].depth:
            return float(s.wp)
    return None


def decision_record(sit: Situation, lists: dict, judge: Judge | None) -> dict:
    picks = {v: lists[v][0] for v in VARIANTS}
    calls, index = [], {}
    for v in VARIANTS:
        k = call_key(picks[v].call)
        if k not in index:
            index[k] = len(calls)
            calls.append(picks[v].call)
    pick = {v: index[call_key(picks[v].call)] for v in VARIANTS}
    b = picks["base"]
    said = {"miss": picks["miss"].wp - b.wp, "tie": picks["tie"].wp - b.wp, "new": None, "look": None}
    wl = _wp_of(lists["look"], b.call)
    if wl is not None:
        said["look"] = picks["look"].wp - wl
    rec = {"end": sit.end, "shot": sit.shot, "team": sit.team, "hammer": sit.hammer,
           "diff": (sit.score[0] - sit.score[1]) * (1 if sit.team == 0 else -1),
           "two_ply": two_ply_possible(judge.srch, sit) if judge else False,
           "calls": [{"name": c.name, "kind": c.kind, "tol": [int(c.line_tol), int(c.weight_tol)]} for c in calls],
           "pick": pick, "wp": {v: round(float(picks[v].wp), 5) for v in VARIANTS},
           "make": {v: round(float(picks[v].make), 4) for v in VARIANTS},
           "said": {v: (None if x is None else round(float(x), 5)) for v, x in said.items()}}
    if len(calls) > 1 and judge is not None:
        values, V, C, depth = judge(sit, calls)
        gain, se = {}, {}
        for v in REFINEMENTS:
            a, z = pick[v], pick["base"]
            if a == z:
                continue
            s2 = float(np.var(V[a] - V[z], ddof=1)) / V.shape[1]
            if C is not None:
                s2 += float(np.var(C[a] - C[z], ddof=1)) / C.shape[1]
            gain[v] = round(float(values[a] - values[z]), 5)
            se[v] = round(math.sqrt(s2), 5)
        rec["judge"] = {"depth": depth, "values": [round(float(x), 5) for x in values], "gain": gain, "se": se}
    return rec


def play_game(srch: Searcher, judge: Judge, seed: int, skills: tuple, ice: Ice, label: str = "") -> dict:
    """One self-play game of the live AI (8 ends, one extra end, then a tie), recording every decision."""
    score = [0, 0]
    hammer = 1
    end = 0
    ends, recs = [], []
    t0 = time.time()
    paused = 0.0
    while True:
        p = Position()
        pos, alive = p.pos.copy(), p.alive.copy()
        for shot in range(16):
            paused += wait_for_ac()
            team = thrower(shot, hammer)
            sit = Situation(pos, alive, shot, hammer, end, (score[0], score[1]), skills, ice)
            t1 = time.time()
            lists = variant_lists(srch, sit)
            rec = decision_record(sit, lists, judge)
            rec["secs"] = round(time.time() - t1, 1)
            recs.append(rec)
            z = np.random.default_rng([seed, end, shot]).standard_normal(2 + N_SWEEP_DRAWS)
            pos, alive, _ = execute(srch.path_table(sit), sit.params(), pos, alive, shot, hammer,
                                    lists["new"][0].call, skills[team], z)
        k = int(signed_score(pos, alive, 0))
        ends.append({"end": end, "hammer": hammer, "k0": k})
        if k > 0:
            score[0] += k
            hammer = 1
        elif k < 0:
            score[1] += -k
            hammer = 0
        end += 1
        changed = sum(1 for r in recs if "judge" in r and r["end"] == end - 1)
        print(f"    {label} end {end}: {k:+d} -> {score[0]}-{score[1]} ({time.time() - t0 - paused:.0f}s, "
              f"{changed} of 16 calls changed by a refinement)", flush=True)
        if (end >= 8 and score[0] != score[1]) or end >= 9:
            break
    return {"score": score, "ends": ends, "decisions": recs, "secs": round(time.time() - t0 - paused, 1),
            "paused": round(paused, 1)}


def run(out: Path, games: int, hours: float, workers: int, skill: tuple | None, ice_idx: list | None,
        doc: Path | None = None) -> None:
    from .drills import latest_settings
    sk0, ice0 = latest_settings()
    sk = Skill(*(skill or sk0))
    ice = Ice(*(ice_idx or ice0))
    out.mkdir(parents=True, exist_ok=True)
    f_games = out / "games.jsonl"
    done = set()
    if f_games.exists():
        for line in f_games.read_text().splitlines():
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                pass
    meta = {"skill": [sk.line, sk.weight, sk.sweep], "ice": [ice.curl_idx, ice.hoghog_idx, ice.split_idx, ice.split_type],
            "judge_n": JUDGE_N, "judge_reply_n": JUDGE_REPLY_N, "judge_reply_stages": JUDGE_REPLY_STAGES,
            "lookahead_shots": list(LOOKAHEAD_SHOTS),
            "started": time.strftime("%Y-%m-%d %H:%M")}
    if (out / "meta.json").exists():                 # a resumed run keeps its start time
        meta["started"] = json.loads((out / "meta.json").read_text()).get("started", meta["started"])
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    todo = [i for i in range(games) if f"g{7000 + i}" not in done]
    print(f"{len(done)} games done, up to {len(todo)} to play in {hours} h on the charger; skill {meta['skill']}, "
          f"ice {meta['ice']}", flush=True)
    srch = Searcher(workers=workers)
    judge = Judge(srch)
    t0 = time.time()
    paused = 0.0
    try:
        for i in todo:
            paused += wait_for_ac()
            if time.time() - t0 - paused > hours * 3600:
                print("time is up", flush=True)
                break
            gid = f"g{7000 + i}"
            print(f"game {gid}", flush=True)
            try:
                res = play_game(srch, judge, 7000 + i, (sk, sk), ice, gid)
            except Exception:
                traceback.print_exc()
                continue
            paused += res["paused"]
            with f_games.open("a") as f:
                f.write(json.dumps({"id": gid, "seed": 7000 + i, **res}) + "\n")
            print(f"  -> {res['score'][0]}-{res['score'][1]} in {res['secs']:.0f}s", flush=True)
            text = report(out, quiet=True)
            if doc is not None:
                doc.write_text(text)
    finally:
        srch.close()
    text = report(out)
    if doc is not None:
        doc.write_text(text)


# ---------------------------------------------------------------- report

def _load(out: Path) -> list[dict]:
    f = out / "games.jsonl"
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


def considered(rec: dict, v: str) -> bool:
    """The lookahead only acts on its stones (recorded per decision); the others act everywhere."""
    return rec["two_ply"] if v == "look" else True


def per_game(games: list[dict], v: str, shots: tuple | None = None) -> np.ndarray:
    """Per game: [decisions, calls changed, rescored gain summed, said gain summed, said count]."""
    rows = []
    for g in games:
        n = ch = gain = said = ns = 0.0
        for r in g["decisions"]:
            if not considered(r, v) or (shots is not None and r["shot"] not in shots):
                continue
            n += 1
            if r["pick"][v] != r["pick"]["base"]:
                ch += 1
                gain += r.get("judge", {}).get("gain", {}).get(v, 0.0)
                s = r["said"].get(v)
                if s is not None:
                    said += s
                    ns += 1
        rows.append([n, ch, gain, said, ns])
    return np.array(rows, dtype=float).reshape(-1, 5)


def summarize(games: list[dict], v: str, shots: tuple | None = None, boot: int = 2000) -> dict | None:
    G = per_game(games, v, shots)
    if not len(G) or G[:, 0].sum() == 0:
        return None

    def stats(R):
        n, ch, gain, said, ns = R.sum(axis=0)
        return np.array([ch / n if n else np.nan, gain / ch if ch else np.nan, gain / n if n else np.nan,
                         gain / (2 * len(R)), said / ns if ns else np.nan])

    s = stats(G)
    rng = np.random.default_rng(0)
    B = np.array([stats(G[rng.integers(0, len(G), len(G))]) for _ in range(boot)]) if boot and len(G) > 1 \
        else np.full((1, 5), np.nan)
    lo = [float(np.nanpercentile(B[:, j], 2.5)) if np.isfinite(B[:, j]).any() else np.nan for j in range(5)]
    hi = [float(np.nanpercentile(B[:, j], 97.5)) if np.isfinite(B[:, j]).any() else np.nan for j in range(5)]
    n, ch = G[:, 0].sum(), G[:, 1].sum()
    return {"n": int(n), "changed": int(ch), "rate": s[0], "when": s[1], "when_lo": lo[1], "when_hi": hi[1],
            "per": s[2], "game": s[3], "game_lo": lo[3], "game_hi": hi[3], "said": s[4], "games": len(G)}


def _pp(x: float, digits: int = 2) -> str:
    return "–" if x is None or not np.isfinite(x) else f"{100 * x:+.{digits}f}"


def verdict(s: dict) -> str:
    if not np.isfinite(s["game_lo"]):
        return "too few games"
    if s["game_lo"] > 0:
        return "helps"
    if s["game_hi"] < 0:
        return "costs"
    return "too close to call"


def report(out: Path, quiet: bool = False) -> str:
    games = _load(out)
    meta = json.loads((out / "meta.json").read_text()) if (out / "meta.json").exists() else {}
    nd = sum(len(g["decisions"]) for g in games)
    look = lookahead_stones(tuple(meta.get("lookahead_shots", (12, 13, 14))))
    labels = dict(LABELS, look=f"Reply lookahead ({look})")
    lines = [f"# Per-decision test of the 2026-12-12 refinements ({out.name})", "",
             "The AI with all three refinements played itself in the physics replica (`engine/ablation.py`). At every "
             "decision the same position was also searched with the refinements off, and with each one switched on "
             f"alone. Whenever that changed the call, every call picked was scored again on {meta.get('judge_n', JUDGE_N)} "
             f"new throws, the same throws for each; on {look} the rescoring allows for the opponent's best reply, searched with "
             "4× the throws of the live lookahead and a stronger reply search. Win chance for the team throwing, in "
             "percentage points; positive means the refinement helps.", "",
             f"Skill {meta.get('skill')} for both teams, ice {meta.get('ice')}. {len(games)} games, {nd} decisions "
             f"(started {meta.get('started')}).", "",
             "| Refinement | Calls it changed | Gain when it changed (95% range) | Per team per game (95% range) | "
             "Verdict |", "|---|---|---|---|---|"]
    rows = {}
    for v in REFINEMENTS:
        s = summarize(games, v)
        rows[v] = s
        if not s:
            continue
        lines.append(f"| {labels[v]} | {s['changed']} of {s['n']} ({100 * s['rate']:.0f}%) | "
                     f"{_pp(s['when'])} ({_pp(s['when_lo'])} to {_pp(s['when_hi'])}) | "
                     f"{_pp(s['game'], 1)} ({_pp(s['game_lo'], 1)} to {_pp(s['game_hi'], 1)}) | {verdict(s)} |")
    lines += ["", "Per team per game: the rescored gains summed over one team's decisions in a game, which is, to "
              "first order, how much the refinement changes that team's chance of winning the game. The ranges come "
              "from resampling whole games.", "",
              "## What the search thought at the time", "",
              "The search's own value of each change (what the coach's cards show), next to the rescoring, over the "
              "same changed calls. A search that picks the best of several noisy estimates is flattered by its own "
              "noise, so the rescoring is usually lower.", "",
              "| Refinement | Search said, when it changed the call | Rescoring found |", "|---|---|---|"]
    for v in ("miss", "look", "tie"):
        s = rows.get(v)
        if s and s["changed"]:
            lines.append(f"| {labels[v]} | {_pp(s['said'])} | {_pp(s['when'])} |")
    lines += ["", "## By stone", "", "Gain when it changed, in points of win chance (calls changed).", "",
              "| Refinement | Stones 1–6 | Stones 7–12 | Stones 13–15 | Stone 16 |", "|---|---|---|---|---|"]
    groups = (tuple(range(0, 6)), tuple(range(6, 12)), tuple(range(12, 15)), (15,))
    for v in REFINEMENTS:
        cells = []
        for sh in groups:
            s = summarize(games, v, sh, boot=0)
            cells.append("–" if not s or not s["changed"] else f"{_pp(s['when'])} ({s['changed']})")
        lines.append(f"| {labels[v]} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    if games:
        (out / "report.md").write_text(text)
    if not quiet:
        print(text)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", type=Path, default=OUT_DEFAULT / time.strftime("run_%Y%m%d"))
    r.add_argument("--games", type=int, default=12, help="this many games in all (a resumed run keeps its games)")
    r.add_argument("--hours", type=float, default=3.0, help="start no new game after this long on the charger")
    r.add_argument("--workers", type=int, default=7)
    r.add_argument("--skill", default="", help="line,weight,sweep for both teams (default: yours)")
    r.add_argument("--ice", default="", help="curl,hoghog,split,type indices (default: your latest game's)")
    r.add_argument("--doc", type=Path, default=None, help="also write the report here after every game")
    p = sub.add_parser("report")
    p.add_argument("out", type=Path)
    p.add_argument("--doc", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.out, a.games, a.hours, a.workers,
            tuple(int(x) for x in a.skill.split(",")) if a.skill else None,
            [int(x) for x in a.ice.split(",")] if a.ice else None, a.doc)
    else:
        text = report(a.out)
        if a.doc is not None:
            a.doc.write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Scenario drills: positions to practise calls on, inside the game.

Sources, all stored in the same form (data/drills/*.json):
- your games: the shots where your call cost the most win chance (`build` re-grades every shot
  you threw in data/games/ with the current engine);
- classics: standard strategy situations (5-rock openings, must-steal ends, blank or take one,
  last-stone draws, runbacks, raises, ticks...), in `CLASSICS` below;
- practice: random realistic positions from self-play at your skill;
- late: the last four stones of an end (where your calls cost the most): your own late-stone
  positions that cost win chance, plus self-play positions from ends 6-8 and extra ends at your
  skill, kept only when the choice matters (the best call beats the third-best by 2+ points).
  `Late-End Drills.command` runs just these (`--drill-set late`).

Drill frame: the team with the hammer is always team 1 (Blue), the way the drill game is started
("Positions A;B"), so the thrower at shot s is team 1 when s is odd. Stones are team*8 + number,
numbers in delivery order. `delivery(d)` turns a drill into the bridge's drill_setup list.

  .venv/bin/python -m engine.drills build [--think 6] [--min-loss 0.02]   # from your games
  .venv/bin/python -m engine.drills practice --n 30                      # random positions
  .venv/bin/python -m engine.drills late --n 30                          # last-four-stones set
  .venv/bin/python -m engine.drills list
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .noise import Skill
from .game_process import ROOT
from .rules import in_house, thrower

DRILL_DIR = ROOT / "data" / "drills"
STATS = DRILL_DIR / "stats.json"


# ---------------------------------------------------------------- drill form

def make(id_: str, title: str, shot: int, stones: dict, end: int = 0, score=(0, 0), note: str = "",
         source: str = "classic", **extra) -> dict:
    """A drill in the drill frame (team 1 has the hammer). `stones`: index -> (x, y), in play only."""
    return {"id": id_, "title": title, "source": source, "shot": int(shot), "end": int(end),
            "score": [int(score[0]), int(score[1])], "note": note,
            "stones": {str(int(i)): [float(x), float(y)] for i, (x, y) in stones.items()}, **extra}


def to_frame(pos, alive, hammer: int, score, skills=None) -> tuple[dict, list, list | None]:
    """Stones / score / skills of a game position re-indexed so the hammer team is team 1."""
    swap = hammer == 0
    stones = {}
    for i in range(16):
        if alive[i]:
            j = (i + 8) % 16 if swap else i
            stones[j] = (float(pos[i][0]), float(pos[i][1]))
    sc = [score[1], score[0]] if swap else [score[0], score[1]]
    sk = None if skills is None else ([skills[1], skills[0]] if swap else [skills[0], skills[1]])
    return stones, sc, sk


def delivery(d: dict) -> list:
    """Where each stone thrown before the drill shot lies, in delivery order ([x, y] or None = out)."""
    st = {int(k): v for k, v in d["stones"].items()}
    out = []
    for k in range(d["shot"]):
        i = (1 if k % 2 else 0) * 8 + k // 2
        out.append(st.get(i))
    return out


def you(d: dict) -> int:
    return thrower(d["shot"], 1)


def situation_text(d: dict) -> str:
    """'End 7 of 8 · you're down 1 · you have the hammer · your 6th stone (shot 11 of 16)'."""
    me = you(d)
    diff = d["score"][me] - d["score"][1 - me]
    sc = "tied" if diff == 0 else (f"you're up {diff}" if diff > 0 else f"you're down {-diff}")
    ham = "you have the hammer" if me == 1 else "they have the hammer"
    end = "extra end" if d["end"] >= 8 else f"end {d['end'] + 1} of 8"
    n = d["shot"] // 2 + 1
    nth = {1: "1st", 2: "2nd", 3: "3rd"}.get(n, f"{n}th")
    return f"{end[0].upper() + end[1:]} · {sc} · {ham} · your {nth} stone (shot {d['shot'] + 1} of 16)"


# ---------------------------------------------------------------- classics
# (x: negative = left as you look down the sheet; y: 0 = tee line, 6 = back of the house is
# y = -6, the hog line is y = 21). Team 0 = Yellow (no hammer), team 1 = Blue (hammer).
Y = lambda n: n          # noqa: E731
B = lambda n: 8 + n      # noqa: E731

CLASSICS = [
    make("c01", "Lead stone without hammer", 0, {}, 0, (0, 0),
         "First stone of the game, tied, they have the hammer."),
    make("c02", "Answer a centre guard with hammer", 1, {Y(0): (0.0, 13.5)}, 0, (0, 0),
         "They opened with a centre guard. The 5-rock rule protects it until the 6th stone."),
    make("c03", "Build the centre without hammer", 2, {Y(0): (0.1, 12.5), B(0): (2.8, 13.0)}, 1, (1, 0),
         "Your centre guard is up; they put a corner guard on the right."),
    make("c04", "Two centre guards against you", 3, {Y(0): (0.0, 15.0), Y(1): (-0.2, 10.5), B(0): (-3.0, 12.0)},
         2, (1, 1), "Both their guards are on the centre line: the no-tick rule protects them too."),
    make("c05", "Protect a lead without hammer", 0, {}, 6, (3, 0),
         "Up 3 with two ends to play, they have the hammer."),
    make("c06", "Down 2 with hammer, end 7", 1, {Y(0): (0.0, 3.5)}, 6, (2, 0),
         "You need a big end. They drew to the top of the four-foot."),
    make("c07", "Last end, tied: last stone for the win", 15,
         {Y(0): (0.0, 13.0), Y(1): (0.9, 1.3), Y(3): (-2.6, 4.2), Y(5): (3.1, -2.4),
          B(1): (-2.4, -2.9), B(4): (2.6, 11.0), B(5): (-4.1, 0.8)},
         7, (5, 5), "Last stone of the game. They are sitting shot in the top four-foot."),
    make("c08", "Last end, down 1 with hammer: you need two", 15,
         {Y(1): (2.0, 2.4), Y(3): (-0.6, 12.0), Y(6): (3.6, -1.2),
          B(2): (-1.0, 0.5), B(5): (-3.4, 3.4), B(6): (1.9, 11.5)},
         7, (6, 5), "You're sitting one; their stone at the top right is second shot."),
    make("c09", "Last end, up 1 without hammer", 8,
         {Y(1): (1.4, 3.6), B(0): (-1.1, 0.9), B(2): (2.3, -2.0), B(3): (-0.4, 11.0)},
         7, (5, 4), "Up one in the last end; they have two in the house and a guard."),
    make("c10", "Must steal: first stone", 0, {}, 7, (4, 5),
         "Last end, down 1, they have the hammer: you need to steal two to win... or one to tie."),
    make("c11", "Must steal: stack the centre", 2, {Y(0): (0.0, 14.0), B(0): (3.0, 12.5)}, 7, (4, 5),
         "Last end, down 1 without hammer. They answered your centre guard with a corner guard."),
    make("c12", "Their shot stone is buried", 10,
         {Y(0): (-2.8, 13.0), Y(2): (2.6, -3.0), Y(4): (-3.0, 2.0),
          B(0): (0.2, 0.3), B(1): (0.0, 11.8), B(3): (-2.2, -3.6), B(4): (3.3, 2.1)},
         3, (2, 2), "Their stone on the button is behind a centre guard."),
    make("c13", "Two of theirs, wide open", 9,
         {Y(1): (-1.5, 1.0), Y(2): (1.9, -0.5), Y(3): (-4.6, 9.0), B(0): (3.5, -4.4), B(3): (4.2, 14.0)},
         4, (3, 2), "They have two in the house, side by side and open."),
    make("c14", "Their stone behind your guard", 12,
         {Y(0): (0.2, 10.0), Y(3): (-3.6, -3.0), B(1): (0.0, 1.0), B(3): (2.5, 3.0), B(4): (-1.8, 13.2)},
         4, (3, 3), "Their shot stone sits right behind your centre guard."),
    make("c15", "Raise for shot", 10,
         {Y(0): (0.4, 9.5), Y(2): (-3.4, -2.6), B(1): (1.5, 2.5), B(2): (4.0, 12.0), B(4): (-2.6, 3.9)},
         2, (1, 1), "Your guard is in front; they're sitting shot at the top of the four-foot."),
    make("c16", "Their corner guard (5-rock window)", 2, {Y(0): (0.0, 13.0), B(0): (2.8, 12.0)}, 0, (0, 0),
         "You lead off with a centre guard, they answered with a corner guard."),
    make("c17", "Blank or take one?", 15,
         {Y(2): (-4.0, -2.0), Y(5): (2.6, 13.5), B(3): (-3.1, 12.5), B(6): (4.4, 8.0)},
         5, (3, 3), "Tied with hammer, two ends left. Their only stone in the house is in the back twelve-foot."),
    make("c18", "Up 2 with hammer in the last end", 5,
         {Y(0): (0.0, 14.0), Y(1): (2.6, 12.5), Y(2): (-0.5, 2.0), B(1): (1.4, -1.6)},
         7, (3, 5), "The 5-rock window is over: their centre and corner guards can come out now."),
    make("c19", "Hit and hide", 11,
         {Y(1): (0.0, 0.3), Y(4): (2.0, -3.0), Y(5): (3.9, 4.0), B(2): (-1.6, 12.0), B(4): (2.2, 13.0)},
         3, (2, 3), "Their stone is on the button; you have a guard on the left."),
    make("c20", "Come around for shot", 7,
         {Y(1): (1.2, 2.0), Y(3): (-3.8, 3.6), B(0): (0.0, 11.5), B(2): (2.6, -3.1)},
         2, (2, 0), "Your centre guard is in place; their stone at the top of the four-foot is shot."),
    make("c21", "Split the house", 8,
         {Y(1): (-1.0, 9.0), Y(2): (-3.3, -1.8), B(0): (1.5, 1.0), B(1): (3.6, 12.0), B(3): (-0.5, -3.6)},
         3, (2, 2), "They're sitting two: one at the top right of the four-foot and one at the back, just inside "
                    "your stone on the left. You have a guard left of centre."),
    make("c22", "Last stone: draw for two", 15,
         {Y(2): (0.5, 3.9), Y(5): (-2.8, 12.0), Y(6): (3.4, -3.5),
          B(2): (-1.2, -1.5), B(5): (1.9, 12.6), B(6): (-0.3, 13.5)},
         3, (1, 2), "You're sitting one in the back four-foot; their closest stone is at the top of the "
                    "eight-foot, so a second stone inside it scores two."),
    make("c23", "Guard your shot stone", 13,
         {Y(1): (-3.3, -3.5), Y(4): (4.4, 1.0), Y(6): (-5.0, 9.0), B(3): (0.2, 0.6), B(5): (2.9, -4.1)},
         4, (3, 3), "You're sitting shot on the button and nothing is in front of it."),
    make("c24", "Peel or draw?", 6,
         {Y(0): (0.1, 14.0), Y(1): (-2.7, 11.6), Y(2): (1.0, 2.4), B(0): (-0.6, -1.2), B(2): (3.1, 13.0)},
         5, (4, 2), "Up 2 without hammer. They sit one in the four-foot and have a corner guard on the right; "
                    "the centre guard and the left corner guard are yours."),
]


# ---------------------------------------------------------------- stats

def load_stats() -> dict:
    try:
        return json.loads(STATS.read_text())
    except Exception:
        return {}


def record(drill_id: str, grade: str, loss: float, call: str):
    s = load_stats()
    e = s.setdefault(drill_id, {"attempts": 0, "best_loss": None, "history": []})
    e["attempts"] += 1
    e["best_loss"] = loss if e["best_loss"] is None else min(e["best_loss"], loss)
    e["history"] = (e["history"] + [{"when": time.strftime("%Y-%m-%d %H:%M"), "grade": grade,
                                     "loss": round(loss, 4), "call": call}])[-10:]
    DRILL_DIR.mkdir(parents=True, exist_ok=True)
    STATS.write_text(json.dumps(s, indent=1))


LATE_SHOT = 12          # stones 13-16


def load_all(subset: str | None = None) -> list[dict]:
    """Every drill: your games first (worst first), then classics and practice positions. With
    subset="late", only the last four stones of an end: your games, then the late set, then the rest."""
    out, seen = [], set()
    for f in sorted(DRILL_DIR.glob("*.json")):
        if f.name == STATS.name:
            continue
        try:
            for d in json.loads(f.read_text()):
                if d["id"] not in seen:          # the same game position can be in two files
                    seen.add(d["id"])
                    out.append(d)
        except Exception as e:
            print(f"skipping {f.name}: {e}")
    games = sorted((d for d in out if d.get("source") == "game"), key=lambda d: -d.get("loss", 0.0))
    practice = [d for d in out if d.get("source") == "practice"]
    late = [d for d in out if d.get("source") == "late"]
    if subset == "late":
        return [d for d in games + late + list(CLASSICS) + practice if d["shot"] >= LATE_SHOT]
    return games + list(CLASSICS) + practice + late


def order(drills: list[dict]) -> list[dict]:
    """Not tried yet first (in source order), then the ones you've done worst on, most recent miss first."""
    st = load_stats()
    fresh = [d for d in drills if d["id"] not in st]
    tried = [d for d in drills if d["id"] in st]
    tried.sort(key=lambda d: -(st[d["id"]]["history"][-1]["loss"] if st[d["id"]]["history"] else 0.0))
    return fresh + tried


# ---------------------------------------------------------------- building from games

def _game_drills(think: float, min_loss: float, max_n: int, min_shot: int = 0) -> list[dict]:
    from .callread import read_call
    from .coach import grade                 # the in-game coach's grade (one rule everywhere)
    from .review import load                 # positions under the live engine's rule (latest before delivery)
    from .rules import delivered_index
    from .search import Searcher, Situation
    from .server import controls_to_call, infer_intent
    searcher = Searcher()
    found = []
    try:
        for path in sorted((ROOT / "data" / "games").glob("game_*.jsonl")):
            pre, deliv, _, _ = load(path)
            keys = sorted(k for k, d in deliv.items() if d.get("by") == "human" and k in pre and k[1] >= min_shot)
            for key in keys:
                st, dv = pre[key], deliv[key]
                sit = Situation.from_state(st)
                mine = infer_intent(searcher.path_table(sit), sit, controls_to_call(dv["call"]))
                ranked = searcher.choose(sit, budget_s=think, top=3, extra_calls=[mine])
                me = next((s for s in ranked if s.call == mine), None)
                others = sorted((s for s in ranked if s.call != mine), key=lambda s: -s.wp)
                if me is None or not others:
                    continue
                loss = max(0.0, others[0].wp - me.wp)
                g = grade(max(others[0].wp, me.wp), me.wp)[0]
                print(f"{path.stem} end {key[0] + 1} shot {key[1] + 1}: -{loss:.1%} ({g})", flush=True)
                if loss < min_loss:
                    continue
                stones, score, skills = to_frame(sit.pos, sit.alive, sit.hammer, st["totals"],
                                                 [list(sk) for sk in st["skills"]])
                what = mine.kind
                try:                      # name your call the way the call read would
                    alive = sit.alive.copy()
                    alive[delivered_index(sit.shot, sit.hammer)] = False
                    rd = read_call(searcher.path_table(sit), sit.params(), sit.pos, alive, sit.team, mine.weight,
                                   mine.cw, mine.broom_x, None, shot=sit.shot, hammer=sit.hammer)
                    what = rd.name if rd is not None else what
                except Exception:
                    pass
                day = path.stem.split("_")[1]
                found.append(make(
                    f"g-{path.stem.split('_', 1)[1]}-e{key[0] + 1}s{key[1] + 1}",
                    f"From your game ({day[4:6]}/{day[6:8]}, end {key[0] + 1}, shot {key[1] + 1})",
                    key[1], stones, key[0], score,
                    f"In that game your call read as <b>{what}</b>; the engine rates it {100 * loss:.1f}% "
                    f"win chance below its best.",
                    source="game", loss=round(loss, 4), skills=skills, ice=list(st["ice"])))
    finally:
        searcher.close()
    found.sort(key=lambda d: -d["loss"])
    return found[:max_n]


def latest_settings() -> tuple[tuple, list]:
    """(your skill (line, weight, sweep), ice) from your most recent game log."""
    for f in sorted((ROOT / "data" / "games").glob("game_*.jsonl"), reverse=True):
        sk = ice = None
        for line in f.read_text().splitlines():
            try:
                st = json.loads(line)["msg"].get("state") or {}
            except Exception:
                continue
            if st.get("started"):
                sk, ice = st.get("skills"), st.get("ice")
        if sk and ice:
            return tuple(int(v) for v in sk[0][1:4]), list(ice)
    return (3, 3, 3), [18, 25, 34, 0]


def _practice(n: int, skill: tuple, seed: int, ice_idx=None) -> list[dict]:
    from .physics import Ice, make_params
    from .selfplay import _init, _pt, reach
    rng = np.random.default_rng(seed)
    _init(None, seed)
    ice = Ice(*(ice_idx or latest_settings()[1]))
    out = []
    sk = Skill(*skill)
    while len(out) < n:
        s = int(rng.integers(4, 16))
        end = int(rng.integers(0, 8))
        diff = int(rng.choice([-2, -1, 0, 0, 1, 2]))
        pt = _pt(ice)
        params = make_params(ice, (sk.sweeper_strength, sk.sweeper_strength))
        pos, alive = reach(pt, params, (sk, sk), 1, s, rng)
        if sum(1 for i in range(16) if alive[i] and in_house(*pos[i])) < 2:
            continue        # keep the ones with something to play around
        me = thrower(s, 1)
        score = [3, 3]
        score[me] += max(diff, 0)
        score[1 - me] += max(-diff, 0)
        stones = {i: (float(pos[i, 0]), float(pos[i, 1])) for i in range(16) if alive[i]}
        out.append(make(f"p{seed}-{len(out):03d}", "Practice position", s, stones, end, score, "",
                        source="practice"))
    return out


def _late(n: int, skill: tuple, seed: int, think: float, min_spread: float = 0.02, ice_idx=None) -> list[dict]:
    """Self-play positions at stones 13-16 of ends 6-8 and extra ends, both teams at `skill`, with
    2+ stones in the house, kept when the best call beats the third-best different call by
    `min_spread` (so the choice matters)."""
    from .physics import Ice, make_params
    from .search import Searcher, Situation
    from .selfplay import _init, _pt, reach
    rng = np.random.default_rng(seed)
    _init(None, seed)
    ice = Ice(*(ice_idx or latest_settings()[1]))
    sk = Skill(*skill)
    out = []
    searcher = Searcher()
    tries = 0
    try:
        while len(out) < n and tries < 8 * n:
            tries += 1
            s = int(rng.integers(LATE_SHOT, 16))
            end = int(rng.choice([5, 6, 7, 7, 8]))
            diff = int(rng.choice([-2, -1, -1, 0, 0, 1, 1, 2]))       # the thrower's lead
            pt = _pt(ice)
            params = make_params(ice, (sk.sweeper_strength, sk.sweeper_strength))
            pos, alive = reach(pt, params, (sk, sk), 1, s, rng)
            if sum(1 for i in range(16) if alive[i] and in_house(*pos[i])) < 2:
                continue
            me = thrower(s, 1)
            score = [4, 4] if end < 8 else [5, 5]
            if end == 8:
                diff = 0                         # an extra end is played from a tie
            score[me] += max(diff, 0)
            score[1 - me] += max(-diff, 0)
            sit = Situation(pos, alive, s, 1, end, tuple(score), (sk, sk), ice)
            ranked = searcher.choose(sit, budget_s=think, top=12)
            names, vals = set(), []
            for r in sorted(ranked, key=lambda r: (-r.n, -r.wp)):
                if r.call.name not in names and r.n == ranked[0].n:
                    names.add(r.call.name)
                    vals.append(r.wp)
            if len(vals) < 3 or vals[0] - vals[2] < min_spread:
                continue
            stones = {i: (float(pos[i, 0]), float(pos[i, 1])) for i in range(16) if alive[i]}
            label = "Extra end" if end == 8 else f"End {end + 1}"
            out.append(make(f"l{seed}-{len(out):03d}", f"Last stones ({label}, stone {s + 1})", s, stones, end,
                            score, "", source="late", spread=round(vals[0] - vals[2], 4)))
            print(f"late drill {len(out)}/{n}: end {end + 1} stone {s + 1}, spread {vals[0] - vals[2]:.1%}", flush=True)
    finally:
        searcher.close()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="drills from the shots in your games that cost the most")
    b.add_argument("--think", type=float, default=6.0)
    b.add_argument("--min-loss", type=float, default=0.02)
    b.add_argument("--max", type=int, default=40)
    p = sub.add_parser("practice", help="random realistic positions")
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--skill", default="", help="line,weight,sweep skill index for both teams "
                                                "(default: yours in your latest game)")
    p.add_argument("--seed", type=int, default=1)
    lt = sub.add_parser("late", help="the last four stones of an end: your costly ones plus self-play positions")
    lt.add_argument("--n", type=int, default=30)
    lt.add_argument("--skill", default="", help="line,weight,sweep (default: yours in your latest game)")
    lt.add_argument("--seed", type=int, default=1)
    lt.add_argument("--think", type=float, default=8.0)
    lt.add_argument("--min-loss", type=float, default=0.01, help="your own late stones that cost at least this")
    sub.add_parser("list")
    a = ap.parse_args(argv)
    DRILL_DIR.mkdir(parents=True, exist_ok=True)
    if a.cmd == "build":
        ds = _game_drills(a.think, a.min_loss, a.max)
        (DRILL_DIR / "games.json").write_text(json.dumps(ds, indent=1))
        print(f"{len(ds)} drills from your games -> {DRILL_DIR / 'games.json'}")
    elif a.cmd == "practice":
        skill = tuple(int(x) for x in a.skill.split(",")) if a.skill else latest_settings()[0]
        ds = _practice(a.n, skill, a.seed)
        (DRILL_DIR / "practice.json").write_text(json.dumps(ds, indent=1))
        print(f"{len(ds)} practice positions -> {DRILL_DIR / 'practice.json'}")
    elif a.cmd == "late":
        skill = tuple(int(x) for x in a.skill.split(",")) if a.skill else latest_settings()[0]
        mine = _game_drills(a.think, a.min_loss, a.n, min_shot=LATE_SHOT)
        ds = mine + _late(a.n, skill, a.seed, a.think)
        (DRILL_DIR / "late.json").write_text(json.dumps(ds, indent=1))
        print(f"{len(mine)} from your games + {len(ds) - len(mine)} self-play positions -> {DRILL_DIR / 'late.json'}")
    else:
        st = load_stats()
        for d in order(load_all()):
            e = st.get(d["id"])
            tried = f"{e['attempts']} tries, best -{e['best_loss']:.1%}" if e else "new"
            print(f"{d['id']:28s} {d['title'][:44]:44s} {situation_text(d)[:60]:60s} {tried}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

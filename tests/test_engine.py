"""Engine tests: physics port, rules, noise model, win probability, inverse solving.

  .venv/bin/python -m pytest -q tests
"""
from __future__ import annotations

import glob
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine import constants as C  # noqa: E402
from engine.noise import Skill, thrown_broom, thrown_distance  # noqa: E402
from engine.paths import PathTable  # noqa: E402
from engine.physics import Ice, Position, make_params, throw  # noqa: E402
from engine.rules import apply_r6, r7_violation, score_end  # noqa: E402
from engine.wp import WinProb  # noqa: E402


def test_k_matches_game():
    # value the game reported for curl 4.5 ft, 14.5 s hog-to-hog, 3.0 s backline split
    assert Ice(18, 25, 20, 0).k() == pytest.approx(0.430583179, rel=1e-6)


def test_draw_to_button_inverse():
    p = make_params(Ice(18, 25, 34, 0))
    pt = PathTable(p, stride=4)
    for cw in (False, True):
        w = pt.draw_weight_for((0, 0), cw, max_short=1.0)
        bx = pt.broom_for_final(w, cw, (0, 0))
        out, _, _ = throw(Position(), 0, bx, C.DF[w], cw, p)
        assert math.hypot(*out.pos[0]) < 0.15


@pytest.mark.skipif(not glob.glob(str(ROOT / "data/games/m1_*_g*.jsonl")), reason="no game logs")
def test_free_flight_replay_matches_game():
    from engine.replay import load_log, replay
    shots = [s for f in sorted(glob.glob(str(ROOT / "data/games/m1_*_g*.jsonl"))) for s in load_log(Path(f))]
    free = [replay(s)[0] for s in shots if not replay(s)[2]]
    assert len(free) > 10
    assert max(free) < 0.01          # feet; the port of free flight is exact to float precision


def _pos(stones):
    pos = np.zeros((16, 2))
    pos[:, 1] = 200.0
    alive = np.zeros(16, dtype=bool)
    for i, (x, y) in stones.items():
        pos[i] = (x, y)
        alive[i] = True
    return pos, alive


def test_scoring():
    pos, alive = _pos({0: (0.0, 0.5), 1: (1.0, 1.0), 8: (0.0, 2.5)})
    assert score_end(pos, alive) == (0, 2)
    pos, alive = _pos({0: (0.0, 7.5), 8: (5.0, 6.0)})
    assert score_end(pos, alive) == (-1, 0)
    pos, alive = _pos({0: (0.0, 1.0), 8: (1.0, 0.0)})   # exact tie: nobody scores
    assert score_end(pos, alive) == (-1, 0)


def test_free_guard_and_no_tick():
    hammer = 1                     # shot 2 is thrown by team 0 (non-hammer); team 1 rock 0 is a guard
    before, alive = _pos({8: (0.2, 12.0), 0: (0.0, 2.0)})
    # ticked off the centre line but still in play -> R7 violation
    after = before.copy()
    after[8] = (1.3, 11.0)
    assert r7_violation(before, alive, after, alive, 2, hammer)
    # pushed straight back, still touching the centre line -> legal
    after[8] = (0.3, 3.0)
    assert not r7_violation(before, alive, after, alive, 2, hammer)
    # removed from play -> R6 (game) restores and removes the delivered stone
    a_after = alive.copy()
    a_after[8] = False
    pos, al, violated = apply_r6(before, alive, before, a_after, 2, hammer)
    assert violated and al[8] and not al[1]
    # after the 5th stone the guard is no longer protected
    assert not r7_violation(before, alive, after, alive, 5, hammer)


def test_noise_model():
    sk = Skill(4, 4, 4)
    assert thrown_distance(15, 1, sk, np.array([0.0]))[0] == pytest.approx(93.0)
    # light tolerance shifts the mean by -0.75 sigma (sigma = 4/1.5 ft)
    assert thrown_distance(15, 0, sk, np.array([0.0]))[0] == pytest.approx(93.0 - 0.75 * 4 / 1.5)
    # line: sigma = 6 in / 1.5
    assert thrown_broom(1.0, 0, sk, np.array([1.5]))[0] == pytest.approx(1.0 + 0.5)
    z = np.random.default_rng(0).standard_normal(20000)
    d = thrown_distance(15, 1, sk, z)
    assert np.std(d) == pytest.approx(4 / 1.5, rel=0.03)


def test_win_probability_rules():
    w = WinProb(skill_mean=4)
    assert w.wp(8, 2, 0) == 1.0 and w.wp(8, -1, 1) == 0.0
    assert w.wp(9, 0, 0) == 0.5                     # tie after the single extra end
    assert w.wp(0, 0, 0) + w.wp(0, 0, 1) == pytest.approx(1.0)
    assert w.wp(0, 0, 0) > 0.5                      # hammer is worth something
    u = w.end_value_vector(0, 6, 0, 0)              # 7th end, tied, with hammer
    assert u[8] > u[9]                              # blank beats taking one in the 2nd-last end


def test_win_probability_from_models():
    from engine.valuenet import models_key
    from engine.wp import NetWinProb, win_table
    mk = models_key()
    if mk[0] is None or not (Path(mk[0]) / "v00.npz").exists():
        pytest.skip("no trained models")
    ice = Ice(18, 25, 34, 0)
    for lvl in (3, 6):
        s = Skill(lvl, lvl, lvl)
        w = win_table(mk, (s, s), ice)
        assert isinstance(w, NetWinProb)
        assert w.wp(8, 2, 0) == 1.0 and w.wp(8, -1, 1) == 0.0 and w.wp(9, 0, 1) == 0.5
        assert w.wp(0, 0, 0) + w.wp(0, 0, 1) == pytest.approx(1.0, abs=1e-9)   # equal teams
        assert w.wp(0, 0, 0) > 0.5 and w.wp(7, 0, 0) > 0.5                      # hammer is worth something
        for e in range(8):                                                       # a bigger lead is better
            for h in (0, 1):
                v = [w.wp(e, d, h) for d in range(-6, 7)]
                assert all(b >= a - 1e-6 for a, b in zip(v, v[1:]))
        assert abs(w.end_odds(0, 0, 0).sum() - 1.0) < 1e-6
    # a better team is favoured, whoever has the hammer
    w = win_table(mk, (Skill(3, 3, 3), Skill(6, 6, 6)), ice)
    assert w.wp(0, 0, 0) > 0.6 and w.wp(0, 0, 1) > 0.6
    # the table follows the skill: elite-like teams blank in the 2nd-last end, club-like ones take their single
    lo, hi = (win_table(mk, (Skill(k, k, k), Skill(k, k, k)), ice) for k in (2, 6))
    blank_minus_one = lambda t: t.team_wp(0, 7, 0, 0) - t.team_wp(0, 7, 1, 1)   # noqa: E731
    assert blank_minus_one(lo) > 0.1 > blank_minus_one(hi)


# ---- shots found by simulation (engine.combos) -----------------------------------------

def _sheet(stones: dict):
    pos = np.zeros((16, 2))
    pos[:, 1] = 200.0
    alive = np.zeros(16, dtype=bool)
    for i, (x, y) in stones.items():
        pos[i] = (x, y)
        alive[i] = True
    return pos, alive


@pytest.fixture(scope="module")
def pt45():
    return PathTable(make_params(Ice(18, 15, 34, 0)), stride=2)


def test_roll_behind_cover(pt45):
    from engine.combos import combo_calls
    # shot 10, team 1 has the hammer: team 0 (Y) throws. Our guard Y1 left of centre, their B1 on the pin.
    pos, alive = _sheet({0: (-1.5, 12.0), 8: (0.0, 0.3), 9: (3.0, -3.5)})
    rolls = [c for c in combo_calls(pt45, pos, alive, 10, 1) if c.meta.get("combo") == "roll to cover"]
    assert rolls and all(c.kind == "hit" and c.target_stone == 8 and c.meta["cover"] == 0 for c in rolls)
    # the planned resting spot is behind the guard (left of centre, in the house)
    assert all(c.meta["spot"][0] < -0.5 and math.hypot(*c.meta["spot"]) < 6.46 for c in rolls)


def test_tick_respects_no_tick_rule(pt45):
    from engine.combos import light_scan
    # shot 2 (inside the 5-rock window): their corner guard B1 may be ticked, their centre guard B2 not
    pos, alive = _sheet({8: (2.0, 12.0), 9: (0.0, 14.0), 0: (0.0, 3.0)})
    legal = {w.res.first for w in light_scan(pt45, pt45.params, pos, alive, 2, 1) if w.res.kind == "tick"}
    assert 8 in legal and 9 not in legal
    anyway = {w.res.first for w in light_scan(pt45, pt45.params, pos, alive, 2, 1, keep_illegal=True)
              if w.res.kind == "tick"}
    assert 9 in anyway


def test_raise_to_a_spot_and_made(pt45):
    from engine.combos import combo_calls
    from engine.search import made
    pos, alive = _sheet({0: (0.6, 10.0), 8: (-0.8, 1.0), 9: (2.5, -2.0)})
    raises = [c for c in combo_calls(pt45, pos, alive, 10, 1) if c.kind == "raise"]
    assert raises
    c = raises[0]
    sp = c.meta["spot"]
    after = pos.copy()
    after[0] = sp
    assert made(c, after, alive, 5)                   # the raised stone is on its spot
    after[0] = (sp[0] + 2.0, sp[1])
    assert not made(c, after, alive, 5)


def test_coach_cards_compare_end_odds():
    """Side-by-side cards: end odds as whole-point tiles, differences from #1 only when 3+ points,
    coloured by the result (best up = good, worst up = bad, middle = grey); win gaps under 0.5% are level."""
    from engine import coach
    from engine.search import Scored
    from engine.shots import Call
    from engine.wp import KMAX

    def scored(wp, two, one, blank, stolen):
        d = np.zeros(2 * KMAX + 1)
        d[KMAX + 2], d[KMAX + 1], d[KMAX], d[KMAX - 1] = two, one, blank, stolen
        return Scored(Call("draw", "draw", 0.0, 15, False), wp, 128, 0.5, d)

    a = scored(0.520, 0.29, 0.26, 0.01, 0.44)
    b = scored(0.518, 0.33, 0.20, 0.01, 0.46)     # level on win chance, more 2s, fewer 1s
    c = scored(0.505, 0.22, 0.30, 0.01, 0.47)
    assert all("d" not in s for s in coach.outcome_segments(a, True))
    segs = {s["label"]: s for s in coach.outcome_segments(b, True, ref=a)}
    assert segs["Score 2+"]["pct"] == 33 and segs["Score 2+"]["d"] == 4 and segs["Score 2+"]["dcolor"] == coach.UP
    assert segs["Take 1"]["d"] == -6 and segs["Take 1"]["dcolor"] == coach.GREY
    assert "d" not in segs["Blank"] and "d" not in segs["Stolen"]           # +2: within the margin
    segs = {s["label"]: s for s in coach.outcome_segments(c, True, ref=a)}
    assert segs["Score 2+"]["dcolor"] == coach.DOWN and segs["Stolen"]["d"] == 3 and segs["Stolen"]["dcolor"] == coach.DOWN
    notes = coach.tie_notes([a, b, c])
    assert notes[0] == "" and notes[1].startswith("Level with #1") and notes[2] == "1.5% behind #1 on win chance."
    assert coach.tie_notes([a, b, c], mode="loss")[2] == ""
    goal = coach.EndGoal(np.arange(-KMAX, KMAX + 1) >= 0, "score or blank (no steal)")
    assert "(−3 vs #1)" in coach.end_line(c, goal, ref=a)                  # 53% vs 56%
    assert "vs #1" not in coach.end_line(b, goal, ref=a)                        # 54% vs 56%: within the margin


def _scored(name, wp, make, n=128, depth=1, kind="draw", **kw):
    from engine.search import Scored
    from engine.shots import Call
    from engine.wp import KMAX
    d = np.zeros(2 * KMAX + 1)
    d[KMAX] = 1.0
    return Scored(Call(kind, name, kw.pop("broom_x", 0.0), 15, False, target=kw.pop("target", (0.0, 0.0)), **kw),
                  wp, n, make, d, depth=depth)


def test_miss_side_variants_and_words():
    """The 8 other line / weight tolerance settings of a call, and how the coach names a miss side:
    light / heavy for weight; wide / narrow relative to the curl (narrow = toward the target side)."""
    import dataclasses

    from engine import coach
    from engine.search import miss_variants
    from engine.shots import Call
    c = Call("draw", "draw to the button", -2.0, 15, True, 0, 0, target=(0.0, 0.0))   # curls right to the button
    vs = miss_variants(c)
    assert len(vs) == 8 and all(v.meta["default_tol"] == (0, 0) for v in vs) and c.meta == {}
    assert {(v.line_tol, v.weight_tol) for v in vs} | {(0, 0)} == {(a, b) for a in (-1, 0, 1) for b in (0, 1, 2)}
    assert miss_variants(Call("throwaway", "t", 6.6, 34, True)) == []
    assert coach.miss_words(c) == "miss light"
    assert coach.miss_words(dataclasses.replace(c, line_tol=1, weight_tol=2)) == "miss heavy and narrow"
    assert coach.miss_words(dataclasses.replace(c, line_tol=-1, weight_tol=1)) == "miss wide"
    straight = Call("hit", "peel", 0.1, 34, True, -1, 1, target=(0.0, 10.0))
    assert coach.miss_words(straight) == "miss left"
    assert coach.miss_words(dataclasses.replace(straight, line_tol=0)) == ""
    s = _scored("draw to the button", 0.6, 0.4, weight_tol=2, meta={"default_tol": (0, 0)})
    s.miss_gain = 0.006
    assert coach.miss_change(s) == "Miss side: <b>heavy</b> instead of the usual light: +0.6% win chance."
    s2 = _scored("raise B6", 0.4, 0.37, kind="raise", line_tol=-1, weight_tol=1, broom_x=3.0, target=(1.0, 4.0),
                 meta={"default_tol": (0, 1)})
    s2.miss_gain = 0.04
    assert coach.miss_change(s2) == "Miss side: <b>narrow</b>: +4.0% win chance over centre / neutral tolerances."
    assert "miss heavy" in coach.call_detail(s.call) and "miss heavy" in coach.banner(s, True)
    s.miss_gain = 0.0
    assert coach.miss_change(s) == ""


def test_live_ai_settings_after_the_per_decision_test():
    """docs/REFINEMENTS.md: the near-tie rule cost 2.3% a game, the lookahead only helps the shown
    numbers on stone 15."""
    from engine import search
    assert search.LOOKAHEAD_SHOTS == (14,) and search.lookahead_stones() == "stone 15"
    assert search.lookahead_stones((12, 13, 14)) == "stones 13–15"
    import inspect
    defaults = inspect.signature(search.Searcher.__init__).parameters
    assert defaults["near_tie"].default is False and defaults["miss_side"].default is True
    assert defaults["lookahead"].default is True


def test_near_tie_prefers_the_easier_call():
    """Within 0.5% of the best win chance, a call 10+ points easier to make goes first, with a note;
    a bigger gap, a small make difference or fewer throws leave the order alone."""
    from engine.search import near_tie_pick
    a = _scored("tap back B4", 0.560, 0.16)
    b = _scored("hit Y4 and roll right", 0.557, 0.45)
    c = _scored("draw to the four-foot", 0.540, 0.90)
    out = near_tie_pick([a, b, c])
    assert out[0] is b and "easier to make (45% vs 16%)" in b.tie_note and a.tie_note == ""
    assert near_tie_pick([a, c]) == [a, c]                                  # 2 points apart: not level
    assert near_tie_pick([a, _scored("x", 0.559, 0.20)])[0] is a            # only 4 points easier
    assert near_tie_pick([a, _scored("y", 0.559, 0.60, n=48)])[0] is a      # not on the same throws
    out = near_tie_pick([b, a])                                             # a stale note is cleared
    assert out[0] is b and b.tie_note == ""


def test_coach_panels_show_miss_side_reply_and_tie():
    from engine import coach
    from engine.noise import Skill
    from engine.physics import Ice, Position
    from engine.search import Situation
    p = Position()
    sit = Situation(p.pos, p.alive, 13, 1, 6, (4, 4), (Skill(6, 6, 6), Skill(6, 6, 6)), Ice(18, 25, 34, 0))
    a = _scored("tap back B4", 0.560, 0.16, depth=2)
    b = _scored("hit Y4 and roll right", 0.557, 0.45, depth=2, kind="hit")
    c = _scored("draw to the four-foot", 0.540, 0.90, depth=2)
    panel = coach.hint_panel(sit, [b, a, c])
    # the best call goes first; the level, easier one says so (since 2026-12-13 it isn't put first)
    assert panel["cards"][0]["headline"].startswith("Tap") and "easier to make" not in panel["cards"][0]["why"]
    assert "Level with #1" in panel["cards"][1]["why"] and "easier to make (45% vs 16%)" in panel["cards"][1]["why"]
    assert any("Stone 15: these numbers allow for the other team's best reply" in line for line in panel["lines"])
    mine = _scored("your call", 0.50, 0.3, weight_tol=0)
    better = _scored("your call", 0.508, 0.3, weight_tol=2)
    better.miss_gain = 0.008
    q = coach.quiz_panel(sit, mine, [a], better_miss=better)
    assert "<b>heavy</b> would add +0.8% win chance" in q["note"] and "(yours: light;" in q["note"]


def test_review_counts_retakes(tmp_path):
    """A stone taken back with Undo shows as two deliveries; older logs had no result for the retake."""
    import json

    from engine.review import load
    msgs = [{"type": "delivered", "end": 0, "shot": 12, "by": "human", "call": {}},
            {"type": "shot_result", "end": 0, "shot": 12},
            {"type": "delivered", "end": 0, "shot": 12, "by": "human", "call": {"weight": 30}}]
    log = tmp_path / "g.jsonl"
    log.write_text("\n".join(json.dumps({"dir": "in", "t": 0, "msg": m}) for m in msgs))
    counts = {}
    _, deliv, results, _ = load(log, counts)
    assert counts[(0, 12)] == [2, 1] and deliv[(0, 12)]["call"] == {"weight": 30}


def test_late_drill_subset(tmp_path, monkeypatch):
    import json

    from engine import drills
    monkeypatch.setattr(drills, "DRILL_DIR", tmp_path)
    monkeypatch.setattr(drills, "STATS", tmp_path / "stats.json")
    g = drills.make("g-1", "game", 13, {1: (0.0, 0.0)}, source="game", loss=0.03)
    (tmp_path / "games.json").write_text(json.dumps([g, drills.make("g-2", "early", 4, {}, source="game", loss=0.05)]))
    (tmp_path / "late.json").write_text(json.dumps([g, drills.make("l1-000", "late", 15, {}, source="late")]))
    ids = [d["id"] for d in drills.load_all("late")]
    assert ids[:2] == ["g-1", "l1-000"] and "g-2" not in ids and ids.count("g-1") == 1
    assert all(d["shot"] >= 12 for d in drills.load_all("late"))
    assert "g-2" in [d["id"] for d in drills.load_all()]


def test_match_schedule_and_report_math(tmp_path):
    import json

    from engine import match
    sch = match.schedule(pairs_v1=2, selfplay=1, pairs_old=1)
    assert [g["id"] for g in sch] == ["old-000-0", "old-000-1", "self-000", "v1-000-0", "v1-000-1", "v1-001-0", "v1-001-1"]
    assert sch[3]["team0"] == "new" and sch[4]["team0"] == "v1" and sch[3]["seed"] == sch[4]["seed"]
    games = [dict(g, result0=r, score=[s0, s1], decisions=[{"team": 0, "wp": 0.8}, {"team": 1, "wp": 0.3}])
             for g, r, s0, s1 in zip(sch, (1.0, 0.0, 1.0, 1.0, 0.0, 0.5, 1.0), (5, 3, 6, 7, 4, 5, 6), (3, 5, 2, 4, 6, 5, 3))]
    st = match._strength(games, "new vs v1", "new")
    # new: 1.0 (as yellow), 1.0 (blue, v1 lost as yellow), 0.5, 0.0 (blue: v1 won as yellow) -> 2.5 / 4
    assert st["games"] == 4 and st["pairs"] == 2 and st["rate"] == pytest.approx(0.625)
    # points for new: +3, +2 (first pair), 0, -3 (second pair) -> pair means +2.5 and -1.5
    assert st["margin"] == pytest.approx(0.5) and st["margin_se"] == pytest.approx(2.0)
    cal = match._calibration(games, ("new vs new",))
    assert cal["n"] == 2 and cal["games"] == 1 and cal["mean_obs"] == pytest.approx(0.5)
    # models' own decisions: 30% as Blue in old-000-0 and 80% as Yellow in old-000-1; it lost both
    own = match._calibration(games, ("new vs models",), engine="models")
    assert own["n"] == 2 and [(round(b[0], 1), b[4]) for b in own["bins"]] == [(0.3, 0.0), (0.8, 0.0)]
    (tmp_path / "games.jsonl").write_text("".join(json.dumps(g) + "\n" for g in games))
    text = match.report(tmp_path, quiet=True)
    assert "Points per game (95% range)" in text and "## Each engine's own numbers in new vs models games" in text


def test_engine_drops_a_stale_ai_turn():
    """You took your stone back (Undo) while the AI was thinking: its call is not sent."""
    import queue

    from engine.server import Engine

    class FakeClient:
        def __init__(self):
            self.inbox = queue.Queue()

    eng = Engine.__new__(Engine)
    from collections import deque
    eng.backlog = deque()
    eng.client = FakeClient()
    st = {"end": 0, "shot": 13, "started": True}
    eng.client.inbox.put({"type": "ui", "state": st})
    assert not eng.turn_is_stale(st) and len(eng.backlog) == 1
    eng.client.inbox.put({"type": "state", "retake": True, "state": {"end": 0, "shot": 12, "started": True}})
    assert eng.turn_is_stale(st) and len(eng.backlog) == 2
    assert eng.next_message()["type"] == "ui"


def test_miss_side_gain_needs_to_beat_its_noise():
    from engine.search import miss_gain_confirmed
    rng = np.random.default_rng(0)
    base = rng.uniform(0.3, 0.7, 128)
    assert miss_gain_confirmed(base, base + 0.004 + rng.normal(0, 0.002, 128)) == pytest.approx(0.004, abs=0.001)
    assert miss_gain_confirmed(base, base + 0.004 + rng.normal(0, 0.05, 128)) is None    # noisy: not shown
    assert miss_gain_confirmed(base, base + 0.0005) is None                               # too small to matter


def test_ablation_report_math(tmp_path):
    """Per-decision test summary: share of calls changed, rescored gain when changed, per team per game
    (two teams a game), and the lookahead counted only where it can act (stones 13-15)."""
    import json

    from engine import ablation as A

    def dec(shot, pick, gain=None, said=None, two=False):
        r = {"shot": shot, "two_ply": two, "pick": dict(zip(A.VARIANTS, pick)),
             "said": {"miss": said, "look": None, "tie": said, "new": None}}
        if gain:
            r["judge"] = {"gain": gain}
        return r

    g1 = {"id": "g1", "decisions": [dec(3, (0, 1, 0, 0, 1), {"miss": 0.004, "new": 0.004}, 0.003),
                                    dec(13, (0, 0, 1, 0, 1), {"look": 0.01, "new": 0.01}, None, True),
                                    dec(5, (0, 0, 0, 0, 0))]}
    g2 = {"id": "g2", "decisions": [dec(8, (0, 0, 0, 1, 1), {"tie": -0.002, "new": -0.002}, -0.001),
                                    dec(12, (0, 0, 0, 0, 0), None, None, True)]}
    (tmp_path / "games.jsonl").write_text(json.dumps(g1) + "\n" + json.dumps(g2) + "\n")
    games = A._load(tmp_path)
    m = A.summarize(games, "miss")
    assert (m["n"], m["changed"]) == (5, 1) and m["when"] == pytest.approx(0.004) and m["said"] == pytest.approx(0.003)
    assert m["game"] == pytest.approx(0.004 / 4)
    lk = A.summarize(games, "look")
    assert (lk["n"], lk["changed"]) == (2, 1) and lk["when"] == pytest.approx(0.01)
    nw = A.summarize(games, "new")
    assert nw["changed"] == 3 and nw["game"] == pytest.approx((0.004 + 0.01 - 0.002) / 4)
    text = A.report(tmp_path, quiet=True)
    assert "| Miss side | 1 of 5 (20%) |" in text and "| Near-tie rule | 1 of 5 (20%) |" in text


def test_cover_guard_in_library_reader_and_make(pt45):
    """Guarding one of our stones off the centre line: the library offers it, the call reader reads it
    (it used to snap a guard within a foot of the centre line to a centre guard), and it counts as
    made only when it ends up on the stone's line from the hack."""
    from engine.callread import read_call
    from engine.search import made
    from engine.shots import cover_spot, generate
    pos, alive = _sheet({0: (1.0, 0.5), 8: (-2.5, 2.5)})          # our Y1 right of the button
    calls = [c for c in generate(pt45, pos, alive, 8, 1, 0) if c.name.startswith("guard our Y1")]
    assert {c.name for c in calls} == {"guard our Y1 (tight)", "guard our Y1 (medium)"}
    assert all(c.kind == "guard" and c.target_stone == 0 for c in calls)
    c = next(c for c in calls if "tight" in c.name)
    rd = read_call(pt45, pt45.params, pos, alive, 0, c.weight, c.cw, c.broom_x, shot=8, hammer=1)
    assert rd is not None and rd.name == "guard our Y1" and rd.kind == "guard"
    sp = cover_spot((1.0, 0.5), 7.5)
    shooter = 1
    on = pos.copy(); on[shooter] = sp; al = alive.copy(); al[shooter] = True
    off = on.copy(); off[shooter] = (sp[0] - 1.0, sp[1])
    assert made(c, on, al, shooter) and not made(c, off, al, shooter)


# ---- 2026-12-17 audit fixes ---------------------------------------------------------------
# (the coach's words and bookkeeping; none of these change which call the AI picks)

def _bridge_state(stones: dict, shot: int, end: int = 2, hammer: int = 1, **flags) -> dict:
    """A bridge-style state: `stones` (index -> (x, y)) in play, the stone to be thrown in the hack.
    Ice and sweepers as the pt45 fixture's path table."""
    shooter = (hammer if shot % 2 else 1 - hammer) * 8 + shot // 2
    rows = []
    for i in range(16):
        t, n = divmod(i, 8)
        inp = i in stones and i != shooter
        x, y = stones[i] if inp else (-6.5 + 13 * t, 126.0 if i == shooter else -17.5 + 0.93 * n)
        rows.append({"team": t, "n": n, "x": float(x), "y": float(y), "in_play": inp, "in_hack": i == shooter,
                     "moving": False, "free_guard": False})
    st = {"started": True, "end": end, "shot": shot, "hammer": hammer, "team_to_throw": shooter // 8,
          "end_complete": False, "game_over": False, "rocks_moving": False, "totals": [2, 2], "stones": rows,
          "skills": [[0, 6, 6, 0], [0, 6, 6, 0]], "ice": [18, 15, 34, 0], "ai_teams": [1]}
    st.update(flags)
    return st


def _in_play(st: dict) -> dict:
    return {s["team"] * 8 + s["n"]: (s["x"], s["y"]) for s in st["stones"] if s["in_play"]}


def _fake_engine(think_s: float = 0.2, **kw):
    """An Engine on a fake bridge (no game; its search workers only start if a search is run)."""
    import queue

    from engine.server import Engine

    class Client:
        def __init__(self):
            self.inbox, self.sent = queue.Queue(), []

        def send(self, cmd, **fields):
            self.sent.append({"cmd": cmd, **fields})

    return Engine(Client(), ai_teams=[1], think_s=think_s, display_delay=0.0, heuristic_teams=[],
                  auto_next_end=False, **kw)


def test_engine_keeps_the_latest_position_before_delivery():
    """The position a stone is thrown in is the LATEST state before its delivery: after an Undo of
    the AI's stone or a no-tick restore the first one is stale. A retake also clears the delivered
    call and the right-click target; replayed messages (after a reconnect) are recorded, not answered."""
    eng = _fake_engine()
    try:
        h = eng.handle

        def state(stones, shot, reason="rock_in_hack", end=2, top=None, **flags):
            return {"type": "state", "reason": reason, "state": _bridge_state(stones, shot, end, **flags), **(top or {})}

        base = {8: (3.0, -2.0), 0: (-3.0, 2.0), 2: (1.5, 3.0)}
        p1, p2 = {**base, 10: (0.0, 5.0)}, {**base, 10: (-4.0, 0.5)}
        ai = {"type": "delivered", "end": 2, "shot": 5, "team": 1, "by": "ai", "call": {}}
        h(state(base, 5)), h(ai), h(state(p1, 6))
        h({"type": "intent", "end": 2, "shot": 6, "x": 0.0, "y": 0.0})
        h(state(base, 5, top={"retake": True}))             # your Undo takes the AI's stone back
        assert (2, 6) not in eng.pre_state and (2, 5) not in eng.delivered and eng.intent == {}
        h(ai), h(state(p2, 6))                              # it is thrown again, somewhere else
        h(state(p1, 6, reason="request", rocks_moving=True))  # stones moving: not a position
        assert _in_play(eng.pre_state[(2, 6)]) == p2
        bx = -3.0
        ctrl = {"broom_x": bx, "broom_y": 0.0, "weight": 12, "handle": "CCW", "line_tol": 0, "weight_tol": 1}
        h({"type": "delivered", "end": 2, "shot": 6, "team": 0, "by": "human", "call": ctrl})
        h(state(p1, 6, reason="request"))                   # after the delivery: too late to count
        assert _in_play(eng.pre_state[(2, 6)]) == p2
        # the AI ticked your centre guard and you chose "restore": the restored stones are the position
        h(state({0: (1.4, 11.0), 8: (-1.0, 8.0)}, 2, end=3)), h(state({0: (0.0, 12.0)}, 2, "r7_restored", end=3))
        assert _in_play(eng.pre_state[(3, 2)]) == {0: (0.0, 12.0)}
        # the end's last stone taken back: the retake arrives although the end looked finished
        h(state(base, 15, end=4)), h({"type": "delivered", "end": 4, "shot": 15, "team": 1, "by": "ai", "call": {}})
        h(state({**base, 15: (0.0, 0.0)}, 15, "request", end=4, end_complete=True))
        h(state(p2, 15, end=4, top={"retake": True}))
        assert _in_play(eng.pre_state[(4, 15)]) == p2 and (4, 15) not in eng.delivered
        # replayed after a reconnect: kept, but nothing is answered (no feedback panel, no AI call)
        res = {"type": "shot_result", "end": 2, "shot": 6, "hammer": 1, "team": 0, "final": [],
               "attempted": {"broom_x": bx, "broom_y": 0.0, "distance": float(C.DF[12])},
               "thrown": {"broom_x": bx, "distance": float(C.DF[12]), "cw": False, "spin": True}}
        eng.client.sent.clear()
        h({**res, "replayed": True})
        h({"type": "turn", "turn_id": 3, "replayed": True, "state": _bridge_state(p2, 7)})
        h({"type": "delivered", "end": 2, "shot": 7, "team": 1, "by": "ai", "call": {}, "replayed": True})
        assert eng.client.sent == [] and (2, 7) in eng.delivered and (2, 7) in eng.pre_state
        h(res)                                              # the same result, live: feedback as usual
        assert [m["title"] for m in eng.client.sent if m["cmd"] == "panel"] == ["How that throw went"]
    finally:
        eng.searcher.close()


def test_review_load_uses_the_position_the_stone_was_thrown_in(tmp_path):
    """The log reader follows the live rule: latest state before the delivery, and a retake (also of
    the end's last stone, whose delivery and result then come twice) replaces what came before."""
    import json

    from engine.review import load

    def st(shot, tag, **kw):
        return {"started": True, "end": 2, "shot": shot, "tag": tag, **kw}

    msgs = [
        {"type": "state", "reason": "rock_in_hack", "state": st(5, "a")},
        {"type": "delivered", "end": 2, "shot": 5, "by": "ai", "call": {}},
        {"type": "shot_result", "end": 2, "shot": 5},
        {"type": "state", "reason": "rock_in_hack", "state": st(6, "first pass")},
        {"type": "state", "reason": "rock_in_hack", "retake": True, "state": st(5, "b")},    # Undo: the AI's stone
        {"type": "delivered", "end": 2, "shot": 5, "by": "ai", "call": {}},
        {"type": "shot_result", "end": 2, "shot": 5},
        {"type": "state", "reason": "rock_in_hack", "state": st(6, "ticked")},
        {"type": "state", "reason": "r7_restored", "state": st(6, "restored")},
        {"type": "state", "reason": "request", "state": st(6, "moving", rocks_moving=True)},
        {"type": "delivered", "end": 2, "shot": 6, "by": "human", "call": {"weight": 14}},
        {"type": "state", "reason": "request", "state": st(6, "after the throw")},
        {"type": "shot_result", "end": 2, "shot": 6},
        {"type": "state", "reason": "rock_in_hack", "state": st(15, "last")},
        {"type": "delivered", "end": 2, "shot": 15, "by": "human", "call": {"weight": 30}},
        {"type": "shot_result", "end": 2, "shot": 15, "n": 1},
        {"type": "end_result", "end": 2, "scores": [1, 0]},
        {"type": "state", "reason": "rock_in_hack", "retake": True, "state": st(15, "last again")},
    ]
    again = [{"type": "delivered", "end": 2, "shot": 15, "by": "human", "call": {"weight": 15}},
             {"type": "shot_result", "end": 2, "shot": 15, "n": 2}, {"type": "end_result", "end": 2, "scores": [0, 2]}]

    def read(ms):
        log = tmp_path / "g.jsonl"
        log.write_text("\n".join(json.dumps({"dir": "in", "t": 0, "msg": m}) for m in ms))
        counts = {}
        return (*load(log, counts), counts)

    pre, deliv, results, _, counts = read(msgs + again)
    assert pre[(2, 5)]["tag"] == "b" and pre[(2, 6)]["tag"] == "restored" and pre[(2, 15)]["tag"] == "last again"
    assert deliv[(2, 15)]["call"] == {"weight": 15} and results[(2, 15)]["n"] == 2      # replaced, not added
    assert counts[(2, 15)] == [2, 2] and counts[(2, 6)] == [1, 1] and counts[(2, 5)] == [2, 2]
    pre, deliv, results, _, _ = read(msgs)                  # taken back and not thrown again yet
    assert (2, 15) not in deliv and (2, 15) not in results and pre[(2, 15)]["tag"] == "last again"
    # an older log: the last stone's retake was not reported (no state, no second result). The
    # result on file is the first throw's, so it is not passed off as the second one's.
    pre, deliv, results, _, counts = read(msgs[:-1] + again[:1])
    assert deliv[(2, 15)]["call"] == {"weight": 15} and (2, 15) not in results and counts[(2, 15)] == [2, 1]
    assert pre[(2, 15)]["tag"] == "last"


def test_roll_names_say_where_the_shooter_goes(pt45):
    """"Roll left" = the shooter finishes at smaller x (x < 0 is shown on the left), in the call
    library and in the call reader. They were swapped."""
    from engine.callread import read_call
    from engine.shots import generate
    pos, alive = _sheet({8: (0.0, 0.0)})                    # their B1 on the button; Yellow throws stone 7
    shooter, seen = 3, set()
    for c in generate(pt45, pos, alive, 6, 1, 0):
        if c.kind != "hit" or c.weight != 30 or "roll" not in c.name:
            continue
        before = Position()
        before.pos[:], before.alive[:] = pos, alive
        out, _, _ = throw(before, shooter, c.broom_x, C.DF[c.weight], c.cw, pt45.params)
        side = "left" if out.pos[shooter, 0] < 0 else "right"
        assert c.name == f"hit B1 and roll {side} (normal weight)", (c.name, out.pos[shooter])
        assert read_call(pt45, pt45.params, pos, alive, 0, c.weight, c.cw, c.broom_x).name == f"hit B1 and roll {side}"
        seen.add((side, c.cw))
    assert len(seen) == 4                                   # both rolls, both handles


def test_broom_clicked_up_the_sheet_is_read_on_the_tee_line(pt45):
    """The game throws along the hack-to-broom line: a broom clicked beside a guard at y = 10 is
    thrown on x*126/116. Controls, the delivered call and the attempted broom are read that way."""
    from engine.callread import broom_height_note
    from engine.feedback import feedback
    from engine.server import controls_to_call
    assert C.tee_broom_x(3.0) == 3.0 and C.tee_broom_x(2.9, 10.0) == pytest.approx(2.9 * 126 / 116)
    pos, alive = _sheet({8: (2.5, 10.0), 0: (-2.0, 1.0)})   # their corner guard B1; Yellow throws stone 7
    tee = pt45.broom_for_hit(30, True, pos[8], 0.0)         # a nose hit, as the game throws it
    ctrl = {"broom_x": tee * 116 / 126, "broom_y": 10.0, "weight": 30, "handle": "CW"}
    assert controls_to_call(ctrl).broom_x == pytest.approx(tee)
    flat = {k: v for k, v in ctrl.items() if k != "broom_y"}
    assert controls_to_call(flat).broom_x == controls_to_call({**ctrl, "broom_y": 0.0}).broom_x == ctrl["broom_x"]
    before = Position()
    before.pos[:], before.alive[:] = pos, alive
    res = {"attempted": {"broom_x": ctrl["broom_x"], "broom_y": 10.0, "distance": float(C.DF[30])},
           "thrown": {"broom_x": tee, "distance": float(C.DF[30]), "cw": True, "spin": True}, "shot": 6, "hammer": 1}
    lines = feedback(pt45, pt45.params, before, 3, ctrl, res)
    assert "right on your broom" in lines[0]                # it said "3″ right of your broom"
    assert any("hit B1 and stay" in line for line in lines)  # ... and read the nose hit as a roll
    assert "tee line" in broom_height_note(ctrl) and broom_height_note(flat) is None


def test_tap_back_make_counts_back_or_out(pt45):
    """A tap back is made when their stone ends a foot or more further back, or out of play (what a
    clean hit at tap weight does); a raise of our own stone when it moved a foot and is still in play."""
    from engine.search import made
    from engine.shots import W_TAP, Call, generate
    pos, alive = _sheet({8: (0.0, 0.0), 0: (2.0, 3.0)})
    tap = Call("tap", "tap back B1", 0.0, W_TAP, True, target=(0.0, 0.0), target_stone=8)

    def after(i, xy):
        p, a = pos.copy(), alive.copy()
        if xy is None:
            a[i] = False
        else:
            p[i] = xy
        return p, a

    assert made(tap, *after(8, None), 3) and made(tap, *after(8, (0.2, -1.5)), 3)
    assert not made(tap, *after(8, (0.0, -0.5)), 3) and not made(tap, *after(8, (1.5, 0.2)), 3)
    assert not made(tap, pos, alive, 3)                     # untouched
    rais = Call("raise", "raise Y1", 0.0, W_TAP, True, target=(2.0, 3.0), target_stone=0)
    assert made(rais, *after(0, (2.0, 1.0)), 3) and not made(rais, *after(0, None), 3)
    c = next(c for c in generate(pt45, pos, alive, 6, 1, 0) if c.name == "tap back B1" and c.meta["offset"] == 0)
    before = Position()
    before.pos[:], before.alive[:] = pos, alive
    out, _, _ = throw(before, 3, c.broom_x, C.DF[c.weight], c.cw, pt45.params)
    assert c.kind == "tap" and made(c, out.pos, out.alive, 3)   # the perfect throw is a made one


def test_hack_weights_read_and_grade_as_hits(pt45):
    """"Hack" and "Hack+" were read as a tap back but graded as a hit: one limit now (Backline+)."""
    from engine import callread
    from engine.callread import read_call
    from engine.search import Situation
    from engine.server import controls_to_call, infer_intent
    assert callread.TAP_MAX_INDEX == C.TAP_MAX_INDEX == 22
    pos, alive = _sheet({8: (0.0, 4.0), 0: (-2.0, 1.0)})    # their B1, our Y1; Yellow throws stone 7
    sk = Skill(6, 6, 0)
    sit = Situation(pos, alive, 6, 1, 3, (2, 2), (sk, sk), Ice(18, 15, 34, 0))
    for w, kind in ((22, "tap"), (23, "hit"), (24, "hit"), (25, "hit")):
        bx = pt45.broom_for_hit(w, True, pos[8], 0.0)
        rd = read_call(pt45, pt45.params, pos, alive, 0, w, True, bx, shot=6, hammer=1)
        mine = infer_intent(pt45, sit, controls_to_call({"broom_x": bx, "weight": w, "handle": "CW"}))
        assert rd.kind == mine.kind == kind, (w, rd.name, mine.kind)
        assert rd.name == ("tap back their B1" if w == 22 else "hit B1 and stay")


def test_plain_hit_on_a_free_guard_gets_the_five_rock_warning(pt45):
    """A single-stone hit, peel or tap whose perfect throw breaks a free-guard rule says so (only
    multi-stone reads did): the 5-rock rule, and the no-tick rule for a centre-line guard."""
    from engine.callread import read_call, read_lines
    # stone 4, Blue (hammer) throws: Yellow's centre guard Y1 and corner guard Y2 are protected
    pos, alive = _sheet({0: (0.0, 13.0), 1: (3.0, 12.0), 8: (-2.5, 2.0)})
    for w, name in ((36, "peel the guard Y2"), (30, "hit Y2 and stay")):
        bx = pt45.broom_for_hit(w, True, pos[1], 0.0)
        rd = read_call(pt45, pt45.params, pos, alive, 1, w, True, bx, shot=3, hammer=1)
        assert rd.name == name and rd.illegal
        assert sum("5-rock rule" in line for line in read_lines(rd, pt45, pos, alive, w, True, bx)) == 1
    bx = pt45.broom_for_hit(36, True, pos[1], 0.0)          # from the 6th stone on the same peel is legal
    rd = read_call(pt45, pt45.params, pos, alive, 1, 36, True, bx, shot=5, hammer=1)
    assert rd.name == "peel the guard Y2" and not rd.illegal
    assert not any("5-rock" in line for line in read_lines(rd, pt45, pos, alive, 36, True, bx))
    # the no-tick twin: a tap that leaves their centre-line guard in play but off the line. Here
    # one turn carries Y1 across the line's edge and the other sends it straight back.
    pos, alive = _sheet({0: (0.3, 11.0), 1: (3.0, 12.0), 8: (-2.5, 2.0)})
    for cw, broken in ((False, True), (True, False)):
        bx = pt45.broom_for_hit(21, cw, pos[0], 0.0)
        rd = read_call(pt45, pt45.params, pos, alive, 1, 21, cw, bx, shot=3, hammer=1)
        assert rd.name == "tap back their Y1" and not rd.illegal and rd.no_tick == broken
        assert sum("no-tick rule" in line for line in read_lines(rd, pt45, pos, alive, 21, cw, bx)) == int(broken)
    bx = pt45.broom_for_hit(21, False, pos[0], 0.0)
    assert not read_call(pt45, pt45.params, pos, alive, 1, 21, False, bx, shot=5, hammer=1).no_tick


def test_hits_on_our_own_guard_are_named_as_ours(pt45):
    """"Peel the guard B3" for Blue's own B3 read as a peel of theirs, with make % = our guard gone."""
    from engine.callread import read_call
    from engine.shots import generate
    # stone 10, Blue (hammer) throws: Blue's own centre guard B3, Yellow's Y1 at the side of the house
    pos, alive = _sheet({0: (3.0, 1.0), 10: (0.2, 11.0), 8: (-2.0, 2.5)})
    calls = generate(pt45, pos, alive, 9, 1, 1)
    own = [c for c in calls if c.target_stone == 10 and c.kind in ("hit", "peel")]
    assert {c.name for c in own if c.kind == "peel"} == {"clear our guard B3"}
    assert {c.name.split(" (")[0] for c in own if c.kind == "hit"} == {
        "hit our own B3 and stay", "hit our own B3 and roll left", "hit our own B3 and roll right"}
    theirs = [c for c in calls if c.target_stone == 0 and c.kind == "hit"]
    assert theirs and all(c.name.startswith("hit Y1 and ") for c in theirs)
    bx = pt45.broom_for_hit(36, True, pos[10], 0.0)
    assert read_call(pt45, pt45.params, pos, alive, 1, 36, True, bx).name == "clear our guard B3"
    bx = pt45.broom_for_hit(30, True, pos[10], 0.0)
    assert read_call(pt45, pt45.params, pos, alive, 1, 30, True, bx).name == "hit our own B3 and stay"


def test_classic_drill_notes_match_their_stones():
    from engine import drills
    from engine.rules import is_guard

    def facts(d):
        me = drills.you(d)
        pos, alive = _sheet({int(k): tuple(v) for k, v in d["stones"].items()})
        team, n = score_end(pos, alive)
        guards = [i // 8 == me for i in range(16) if alive[i] and is_guard(*pos[i])]
        return team == me, n, guards.count(True), guards.count(False)

    by = {d["id"]: d for d in drills.CLASSICS}
    assert facts(by["c21"])[:2] == (False, 2) and "sitting two" in by["c21"]["note"]
    assert facts(by["c22"])[:2] == (True, 1) and by["c22"]["note"].startswith("You're sitting one")
    assert facts(by["c24"]) == (False, 1, 2, 1)             # they sit one; two guards are ours, one theirs
    assert "They sit one" in by["c24"]["note"] and "are yours" in by["c24"]["note"]


def test_review_grades_like_the_live_coach(tmp_path, monkeypatch, pt45):
    """One grading rule (coach.grade): best 96%, yours 94.5% is an Inaccuracy in the L panel and was
    "good" in the review. The review also reads the broom on the tee line."""
    import inspect
    import json

    from engine import coach, drills, review
    from engine.search import Scored
    from engine.wp import KMAX
    assert coach.grade(0.96, 0.945)[0] == "Inaccuracy" and coach.grade(0.50, 0.485)[0] == "Good call"
    assert coach.grade(0.5, 0.5)[0] == "Excellent call" and coach.grade(0.6, 0.3)[0] == "Blunder"
    assert not hasattr(review, "GRADES") and not hasattr(review, "grade")
    assert "from .coach import grade" in inspect.getsource(drills._game_drills)

    class FakeSearcher:
        def path_table(self, sit):
            return pt45

        def choose(self, sit, budget_s=0.0, top=3, extra_calls=None):
            d = np.zeros(2 * KMAX + 1)
            d[KMAX] = 1.0
            return [_scored("draw to the button", 0.96, 0.5), Scored(extra_calls[0], 0.945, 128, 0.4, d)]

        def close(self):
            pass

    monkeypatch.setattr(review, "Searcher", FakeSearcher)
    raw, y = -3.0, 12.0                                     # a guard, the broom clicked level with it
    tee = C.tee_broom_x(raw, y)
    msgs = [{"type": "state", "reason": "rock_in_hack", "state": _bridge_state({}, 0, end=0)},
            {"type": "delivered", "end": 0, "shot": 0, "team": 0, "by": "human",
             "call": {"broom_x": raw, "broom_y": y, "weight": 5, "handle": "CCW", "line_tol": 0, "weight_tol": 1}},
            {"type": "shot_result", "end": 0, "shot": 0, "team": 0,
             "attempted": {"broom_x": raw, "broom_y": y, "distance": float(C.DF[5])},
             "thrown": {"broom_x": tee + 0.25, "distance": float(C.DF[5]) + 1.0, "cw": False, "spin": True}}]
    log = tmp_path / "game.jsonl"
    log.write_text("\n".join(json.dumps({"dir": "in", "t": 0, "msg": m}) for m in msgs))
    page = review.review(log, think=0.1, out=tmp_path / "r.html").read_text()
    assert ">Inaccuracy</span>" in page and "Inaccuracy: 1" in page and "Excellent call: 0" in page
    assert f"broom {tee:+.2f}" in page and "3 in right, 1.0 ft heavy" in page


def test_ai_still_throws_when_the_search_fails():
    """An exception in the AI's turn or in a coach request no longer ends the engine: the AI retries
    once with a small budget, then throws a plain call and says so; a failed G / L / X says so too."""
    eng = _fake_engine(think_s=8.0)
    try:
        budgets = []

        def boom(sit, budget_s=0.0, **kw):
            budgets.append(budget_s)
            raise RuntimeError("the search exploded")

        eng.searcher.choose = boom
        turn = {"type": "turn", "turn_id": 7, "state": _bridge_state({0: (0.0, 2.0)}, 1)}   # the AI (Blue) to throw
        assert eng.handle(turn) is False
        plays = [m for m in eng.client.sent if m["cmd"] == "play"]
        assert len(plays) == 1 and plays[0]["turn_id"] == 7 and "fallback" in plays[0]["banner"]
        assert budgets == [8.0, 2.0]                        # one retry, with a small budget
        # a worker that died leaves the pool refusing every search: fresh workers before each new try
        old_pool, restarts = eng.searcher.pool, []
        eng.searcher.restart_pool()
        assert eng.searcher.pool is not old_pool
        eng.searcher.restart_pool = lambda: restarts.append(1)

        def dead(sit, budget_s=0.0, **kw):
            from concurrent.futures.process import BrokenProcessPool
            raise BrokenProcessPool("a worker died")

        eng.searcher.choose = dead
        eng.client.sent.clear()
        eng.handle({**turn, "turn_id": 8})
        assert len(restarts) == 2 and [m["turn_id"] for m in eng.client.sent if m["cmd"] == "play"] == [8]
        eng.searcher.choose = boom
        eng.client.sent.clear()
        ui = {"type": "ui", "action": "hint", "controls": {}, "state": _bridge_state({0: (0.0, 2.0)}, 2)}
        assert eng.handle(ui) is False                      # your shot: the hint fails, the engine goes on
        panel = eng.client.sent[-1]
        assert panel["cmd"] == "panel" and "error" in panel["title"] and "<b>G</b> again" in panel["lines"][0]
        # malformed messages are logged, not fatal: run() goes on to the next one (here: the close)
        eng.backlog.extend([{"type": "delivered"}, {"type": "intent"}, {"type": "__closed"}])
        eng.run()
        assert not eng.backlog
    finally:
        eng.searcher.close()


def test_no_hint_or_grade_while_stones_move_or_after_the_end(monkeypatch):
    """G, L or X while stones are moving, once the end is complete, or with a no-tick choice still to
    make: a short note, nothing graded, and a drill records nothing. In a drill only the drill's own
    stone is recorded."""
    from engine import drills
    from engine.search import Scored
    from engine.wp import KMAX
    eng = _fake_engine(drills=True)
    try:
        eng.ai_teams = []                                   # a drill session has no AI team
        eng.drill = drills.make("t1", "test", 2, {0: (0.0, 12.0)}, 4, (3, 3))
        eng.drill_skills = (Skill(6, 6, 0), Skill(6, 6, 0))
        recorded, searches = [], []
        monkeypatch.setattr(drills, "record", lambda *a: recorded.append(a))

        def choose(sit, budget_s=0.0, top=3, extra_calls=None):
            searches.append(sit.shot)
            d = np.zeros(2 * KMAX + 1)
            d[KMAX] = 1.0
            return [_scored("draw to the button", 0.96, 0.5), Scored(extra_calls[0], 0.945, 128, 0.4, d)]

        eng.searcher.choose = choose
        eng.searcher.better_miss_side = lambda sit, me: None
        ctrl = {"broom_x": -3.0, "broom_y": 0.0, "weight": 12, "handle": "CCW", "line_tol": 0, "weight_tol": 1}
        for flag, title in (("rocks_moving", "Wait until the stones stop"), ("end_complete", "This end is over"),
                            ("r7_pending", "Choose the no-tick penalty first")):
            for action in ("hint", "lock_call", "cloud"):
                eng.client.sent.clear()
                st = _bridge_state({0: (0.0, 12.0)}, 2, end=0, **{flag: True})
                eng.handle({"type": "ui", "action": action, "controls": ctrl, "state": st})
                assert [m["title"] for m in eng.client.sent if m["cmd"] == "panel"] == [title]
        assert searches == [] and recorded == []
        ui = {"type": "ui", "action": "lock_call", "controls": ctrl, "state": _bridge_state({0: (0.0, 12.0)}, 2, end=0)}
        eng.handle(ui)                                      # the drill's stone, at rest: graded and recorded
        assert [r[:2] for r in recorded] == [("t1", "Inaccuracy")] and eng.client.sent[-1]["title"] == "Your call, graded"
        # the next stone: graded, but not as the drill (the controls may come in the state alone)
        ui["state"] = _bridge_state({0: (0.0, 12.0), 1: (2.0, 3.0)}, 3, end=0, controls=ui.pop("controls"))
        eng.handle(ui)
        assert searches == [2, 3] and len(recorded) == 1 and eng.client.sent[-1]["title"] == "Your call, graded"
    finally:
        eng.searcher.close()


# ---------------------------------------------------------------- game summary (engine.summary)

def test_summary_reads_grades_from_the_coach_panel():
    """engine.summary takes each grade from the 'Your call, graded' panel in the game log, so it must
    read the panels coach.quiz_panel sends (close and lopsided games, with and without the exact
    numbers in `data`), and tell a call's type from the name on a card."""
    from engine import coach, summary
    from engine.physics import Ice, Position
    from engine.search import Situation
    p = Position()
    sit = Situation(p.pos, p.alive, 13, 1, 6, (4, 4), (Skill(6, 6, 6), Skill(6, 6, 6)), Ice(18, 25, 34, 0))
    mine, best = _scored("your call", 0.50, 0.30, weight_tol=0), _scored("tap back B4", 0.56, 0.45, kind="tap")
    better = _scored("your call", 0.508, 0.3, weight_tol=2)
    better.miss_gain = 0.008
    panel = coach.quiz_panel(sit, mine, [best], better_miss=better)
    g = summary.parse_grade(panel, {"weight": 15})
    assert g.name == "Inaccuracy" and g.loss == pytest.approx(0.06) and g.costly
    assert g.best["name"] == "Tap back B4" and g.best["kind"] == "tap" and (g.best["make"], g.mine_make) == (0.45, 0.30)
    assert set(g.mine_odds) == {"Score 2+", "Take 1", "Blank", "Stolen"} and g.best["call"]["weight"] == 15
    assert g.miss == ("heavy", pytest.approx(0.008)) and g.goal
    assert summary.parse_grade(panel, {"weight": 30}) is None        # a panel about another call is not its grade
    panel.pop("data")                                               # logs before 2026-12-29: the cards alone
    g = summary.parse_grade(panel)
    assert g.loss == pytest.approx(0.06) and g.best["kind"] == "tap"
    lop = coach.quiz_panel(sit, _scored("your call", 0.951, 0.3), [_scored("draw to the button", 0.964, 0.5)])
    lop.pop("data")                                                 # lopsided: loss risk, to a decimal
    g = summary.parse_grade(lop)
    assert (g.name, g.mine_wp, g.best_wp) == ("Inaccuracy", pytest.approx(0.951), pytest.approx(0.964))
    same = summary.parse_grade(coach.quiz_panel(sit, mine, [_scored("draw to the button", 0.501, 0.5)]))
    assert same.name == "Excellent call" and not same.costly and same.best is None
    for name, kind in (("Hit B1 and stay (peel weight)", "hit"), ("Double: B1 and B2 (peel weight)", "double"),
                       ("Raise takeout: our Y5 onto B3 (peel weight)", "runback"), ("Raise our Y3 to the button (draw weight)", "raise"),
                       ("Peel the guard B3", "peel"), ("Clear our guard Y2", "peel"), ("Medium centre guard", "guard"),
                       ("Draw behind Y4 to the top four-foot", "come-around"), ("Tap back B1", "tap"),
                       ("Split: our Y2 and the shooter both into the house (tap weight)", "split"), ("Freeze to our Y6", "freeze"),
                       ("Throw it through (keep it clean)", "throwaway"), ("Draw to the button", "draw")):
        assert summary.kind_of(name) == kind, name


def _summary_log(tmp_path, flag_undo: bool = True):
    """A short game log: an own call the coach marks down, then its card loaded and thrown; an own
    call thrown, taken back and thrown again; then the AI's stone and yours taken back and a different
    call thrown. `flag_undo=False` writes it the way logs before 2026-12-12 did (Undo not flagged)."""
    import json

    from engine import coach
    recs = []
    rec = lambda d, **m: recs.append({"dir": d, "t": 0, "msg": m})                           # noqa: E731

    def state(stones, shot, retake=False):
        m = {"type": "state", "reason": "rock_in_hack", "state": _bridge_state(stones, shot, end=0)}
        if flag_undo:
            m["retake"] = retake
        recs.append({"dir": "in", "t": 0, "msg": m})

    def graded(weight, verdict, win, better=None):
        cards = [{"tag": "yours", "headline": "Your call", "detail": f"“{coach.GAME_WEIGHT_LABELS[weight]}”",
                  "win": win, "make": 0.3, "outcomes": []}]
        if better:
            cards.append({"tag": "better", "name": better[0], "headline": better[0], "win": better[1], "make": 0.5,
                          "outcomes": [], "apply": better[2]})
        rec("out", cmd="panel", slot="coach", title="Your call, graded", verdict=verdict, cards=cards)

    ctrl = lambda bx, w: {"broom_x": bx, "broom_y": 0.0, "weight": w, "handle": "CCW", "line_tol": 0, "weight_tol": 1}   # noqa: E731
    card = {"broom_x": -4.5, "weight": 5, "handle": "CCW", "line_tol": 0, "weight_tol": 1}
    two = {0: (0.0, 12.0), 8: (1.0, 2.0)}
    state({}, 0)
    rec("in", type="ui", action="lock_call", controls=ctrl(-4.4, 15), state=_bridge_state({}, 0, end=0))
    rec("in", type="ui", action="cloud", state=_bridge_state({}, 0, end=0))          # answered after the grade, in order
    graded(15, "Inaccuracy: costs 5% win chance", 0.45, ("Medium centre guard", 0.50, card))
    rec("out", cmd="panel", slot="coach", title="Where your call ends up")
    rec("in", type="applied", name="Medium centre guard", call=card)
    rec("in", type="delivered", end=0, shot=0, team=0, by="human", call=dict(card, broom_y=0.0))
    rec("out", cmd="panel", slot="coach", title="How that throw went")
    state({0: (0.0, 12.0)}, 1)
    rec("in", type="delivered", end=0, shot=1, team=1, by="ai", call=ctrl(1.0, 15))
    state(two, 2)
    rec("in", type="ui", action="lock_call", controls=ctrl(-0.5, 30), state=_bridge_state(two, 2, end=0))
    graded(30, "Excellent call: as good as the best option", 0.52)
    rec("in", type="delivered", end=0, shot=2, team=0, by="human", call=ctrl(-0.5, 30))
    state(two, 3)
    state(two, 2, retake=True)                                      # Undo: your stone back, the same call again
    rec("in", type="delivered", end=0, shot=2, team=0, by="human", call=ctrl(-0.5, 30))
    state(two, 3)
    rec("in", type="delivered", end=0, shot=3, team=1, by="ai", call=ctrl(1.0, 15))
    state(two, 4)
    state(two, 3, retake=True)                                      # Undo twice: the AI's stone, then yours
    state(two, 2, retake=True)
    rec("in", type="delivered", end=0, shot=2, team=0, by="human", call=ctrl(-0.5, 34))
    state(two, 3)
    rec("in", type="delivered", end=0, shot=3, team=1, by="ai", call=ctrl(1.0, 15))
    log = tmp_path / ("game_flag.jsonl" if flag_undo else "game_old.jsonl")
    log.write_text("\n".join(json.dumps(r) for r in recs))
    return log


@pytest.mark.parametrize("flag_undo", [True, False])
def test_summary_tells_own_calls_from_cards_and_counts_undo(tmp_path, flag_undo):
    from engine import summary
    g = summary.scan(_summary_log(tmp_path, flag_undo))
    assert (g.undo_presses, g.extra_throws, g.ai_throws - g.ai_kept) == (3, 2, 1)
    assert [(r["from"], r["to"], r["n"]) for r in g.undo_runs] == [(2, 2, 1), (3, 2, 2)]
    a, b = summary.decisions(g)
    # stone 1: your own call was graded first, then the coach's card was loaded and thrown as it was
    assert (a.source, a.card, a.n_l, a.retakes) == ("card", "Medium centre guard", 1, 0)
    assert a.g.name == "Inaccuracy" and a.g.loss == pytest.approx(0.05) and a.thrown_loss == 0.0
    assert a.first.weight == 15 and a.thrown.weight == 5 and a.first.read is not None
    # stone 3: thrown three times in the same position; your own call is still the first one set
    assert (b.source, b.retakes, b.retake_changed, b.n_l) == ("native", 2, True, 1)
    assert b.first.weight == 30 and b.g.name == "Excellent call" and b.thrown.weight == 34
    assert b.change in ("tuned", "switched") and len(b.trail) == 2
    t = summary.tally([a, b])
    assert t["source"] == {"card": 1, "native": 1} and t["graded"] == 2 and t["first_loss"] == pytest.approx(0.05)


def test_summary_page_and_rules(tmp_path):
    """The page is written next to the log, and a rule needs its pattern twice (or one costly call)."""
    from engine import summary
    page, text = summary.summarise(_summary_log(tmp_path), games=0)
    html = page.read_text()
    assert page.name == "game_flag.summary.html" and "Rules for your next game" in html and "AI card" in html
    assert "<b>3</b> Undo presses" in html and "Undo ×3" in text

    def decision(shot, weight, grade):
        h = summary.Hand(weight, False, 0.0, "L", grade=grade)
        return summary.Decision("g", 0, shot, True, 0, h, h, "native", "first", thrown_loss=grade.loss, trail=[h])

    draw = {"name": "Draw to the button", "kind": "draw", "make": 0.5, "odds": {}, "call": {"weight": 15}}
    bad = summary.Grade("Inaccuracy", 0.50, 0.55, 0.3, {}, draw)
    fine = summary.Grade("Excellent call", 0.50, 0.50, 0.3)
    small = summary.Grade("Good call", 0.50, 0.52, 0.3, {}, draw)
    assert summary.rules([decision(3, 32, small)] + [decision(s, 15, fine) for s in (1, 5, 7)]) == []
    rs = summary.rules([decision(12, 32, bad), decision(14, 32, bad)] + [decision(s, 15, fine) for s in (1, 5, 7)])
    assert [r.title for r in rs] == ["Look for the draw before you call the hit"] and "10 points" in rs[0].body
    assert rs[0].examples[0].startswith("End 1, stone 13: hit at Peel (9 s)")


def test_game_over_opens_the_summary(tmp_path, monkeypatch):
    """At game over in a game against the AI the engine starts engine.summary on its log (its own
    process) and says so; test engines (no log), drills and AI-vs-AI games start nothing."""
    import subprocess
    started = []
    monkeypatch.setattr(subprocess, "Popen", lambda args, **kw: started.append(args))
    eng = _fake_engine()
    try:
        over = {"type": "game_over", "totals": [6, 4], "result": [2, 0]}
        eng.handle(over)
        assert started == [] and eng.client.sent == []              # no log: a test engine
        eng.log_path = tmp_path / "game_x.jsonl"
        eng.handle(dict(over, replayed=True))                       # queued while the engine was away: the moment has passed
        assert started == []
        eng.handle(over)
        assert [a[1:] for a in started] == [["-m", "engine.summary", str(eng.log_path), "--open"]]
        assert [m["title"] for m in eng.client.sent if m["cmd"] == "panel"] == ["Game summary"]
        eng.ai_teams = [0, 1]                                       # the AI plays both teams: nobody to summarise
        eng.handle(over)
        assert len(started) == 1
    finally:
        eng.searcher.close()

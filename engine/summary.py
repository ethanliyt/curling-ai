"""Game summary: what your own calls looked like in a game, and rules for calling better.

  .venv/bin/python -m engine.summary [data/games/game_XXXX.jsonl] [--open] [--games 5]

Built from the game log alone (no search), so it takes a few seconds and runs fine on battery:
- every call you set by hand is read the way the L panel reads it (engine.callread: "come around
  B2 to the left four-foot", with the broom and weight that call needs);
- the grade is the one the coach gave when you pressed L (the panel the engine sent is in the log);
- your OWN call on a stone is the first one you set, before the coach showed an answer. What you
  THREW may be that call, the same shot with the broom or weight moved after the coach's read, a
  different shot, or a card of the AI's that you loaded. The two are counted apart, and so is
  every move of the broom between a grade and the throw (toward the coach's line or away from it);
- Undo is counted: presses, stones thrown again (yours and the AI's), ends replayed.

The page opens with rules: patterns that repeat in your own first calls (the type of shot you pick,
where in the end the costly calls come, your broom against the coach's line, the weight, the miss
side), for this game and across your last few games. Without a log it takes your latest game; the
engine opens it by itself at game over (server.Engine.game_summary). For a deeper regrade of
every stone (10 minutes of search) there is still engine.review.
"""
from __future__ import annotations

import argparse
import html
import json
import math
import re
import statistics
import subprocess
import sys
from collections import Counter, deque
from dataclasses import dataclass, field, replace
from pathlib import Path

from . import coach
from . import constants as C
from .game_process import ROOT
from .shots import stone_label

GAMES = ROOT / "data" / "games"
SAME_BROOM = 0.021            # ft: two brooms this close are the same setting (cards round to 0.1 in)
ON_LINE = 1.5 / 12.0          # ft: a first broom within this of the coach's is "on the line"
LINE_FAR = 8.0 / 12.0         # ft: further than this from the read's line, the read is probably not your target
STEP = 0.5 / 12.0             # ft: a broom move smaller than this is no move
MIN_STONES = 24               # a log with fewer of your stones is not a game worth a "last games" line

UNASKED_PANELS = ("How that throw went", "Drill", "No drills")     # coach panels nobody pressed a key for
GRADE_NAMES = [g for _, g, _ in coach.GRADES]
GRADE_COLOR = {g: c for _, g, c in coach.GRADES}

# ---------------------------------------------------------------- shot vocabulary

KIND_KEYS = (("throw it through", "throwaway"), ("raise takeout", "runback"), ("runback", "runback"),
             ("triple", "triple"), ("double", "double"), ("split", "split"), ("tick", "tick"),
             ("tap back", "tap"), ("raise", "raise"), ("peel", "peel"), ("clear our guard", "peel"),
             ("hit", "hit"), ("freeze", "freeze"), ("come around", "come-around"),
             ("draw behind", "come-around"), ("guard", "guard"), ("draw", "draw"))
# the type of shot, as a skip would say it when comparing two calls
GROUP = {"guard": "guard", "draw": "draw", "come-around": "draw", "freeze": "draw", "tap": "tap", "tick": "tap",
         "raise": "raise", "split": "raise", "hit": "hit", "peel": "hit", "double": "multi", "triple": "multi",
         "runback": "multi", "throwaway": "through"}
WORD = {"guard": ("guard", "guards"), "draw": ("draw", "draws"), "tap": ("tap-back", "tap-backs"),
        "raise": ("raise", "raises"), "hit": ("hit", "hits"), "multi": ("double or runback", "doubles and runbacks"),
        "through": ("throw-through", "throw-throughs")}
# finer families for broom and weight habits (only calls lined up on a stone can be checked)
FAMILY = {"come-around": "Come-arounds", "freeze": "Freezes", "guard": "Cover guards", "draw": "Marked draws",
          "tap": "Tap-backs and raises", "raise": "Tap-backs and raises", "hit": "Hits and peels",
          "peel": "Hits and peels", "double": "Doubles and runbacks", "triple": "Doubles and runbacks",
          "runback": "Doubles and runbacks", "split": "Tap-backs and raises", "tick": "Tap-backs and raises"}
PHASES = (("setup", "stones 1–5", 0, 4), ("middle", "stones 6–11", 5, 10), ("finish", "stones 12–16", 11, 15))
GOOD_BAD = {True: ("Score 2+", "Stolen"), False: ("Steal", "Give up 2+")}


def kind_of(name: str) -> str:
    """The kind of a call from its name on a card ("Hit B1 and stay (peel weight)" -> hit)."""
    n = re.sub(r"\s*\((?:tap|control|normal|peel|draw) weight\)", "", (name or "").lower())
    return next((kind for key, kind in KIND_KEYS if key in n), "draw")


def group_of(kind: str) -> str:
    return GROUP.get(kind, "draw")


def hit_class(w: int) -> str:
    return ("tap" if w <= C.TAP_MAX_INDEX else "hack / board" if w <= 26 else "control" if w <= 29
            else "normal" if w <= 31 else "peel")


def wlabel(w: int) -> str:
    return C.WEIGHT_NAMES[w] if w <= C.DRAW_MAX_INDEX + 1 else coach.GAME_WEIGHT_LABELS[w]


def inches(ft: float) -> str:
    return f"{abs(ft) * 12:.0f}″"


def pc(x: float, d: int = 0) -> str:
    return f"{100 * x:.{d}f}%"


def pts(x: float) -> str:
    """Win chance added up over several stones, in points (a sum of percentages is not a percentage)."""
    v = 100 * x
    n = f"{v:.0f}" if v >= 9.95 else f"{v:.1f}"
    return f"{n} point{'' if n in ('1', '1.0') else 's'}"


def plain(s: str) -> str:
    """Overlay text without its rich-text tags and no-break spaces."""
    return re.sub(r"<[^>]+>", "", s or "").replace("\u00a0", " ").strip()


# ---------------------------------------------------------------- the coach's grade, from the log

@dataclass
class Grade:
    name: str                   # Excellent call ... Blunder
    mine_wp: float
    best_wp: float
    mine_make: float = -1.0
    mine_odds: dict = field(default_factory=dict)
    best: dict | None = None    # the better card: name, kind, make, odds, call (the card's controls)
    miss: tuple | None = None   # (better miss side, win chance it adds)
    goal: str = ""

    @property
    def loss(self) -> float:
        return max(0.0, self.best_wp - self.mine_wp)

    @property
    def costly(self) -> bool:
        """Below 'Excellent call': the coach showed a better call."""
        return self.best is not None and self.name != GRADE_NAMES[0]


def _card_win(card: dict) -> float | None:
    w = card.get("win", -1.0)
    if w is not None and w >= 0:
        return float(w)
    h = plain(card.get("headline", ""))
    m = re.search(r"loss risk (under )?([\d.]+)%", h)
    if m:
        return 1.0 - float(m.group(2)) / 100.0 + (0.0005 if m.group(1) else 0.0)
    m = re.search(r"win (under )?([\d.]+)%", h)
    if m:
        return float(m.group(2)) / 100.0 - (0.0005 if m.group(1) else 0.0)
    return None


def parse_grade(panel: dict, controls: dict | None = None) -> Grade | None:
    """The grade in a 'Your call, graded' panel as the engine sent it. Newer logs carry the numbers
    in the panel's `data`; older ones are read from the cards and the verdict text. With `controls`
    (the call the L press sent), a panel that describes another weight is not taken as its grade."""
    cards = panel.get("cards") or []
    mine = next((c for c in cards if c.get("tag") == "yours"), None)
    if mine is None:
        return None
    if controls and coach.GAME_WEIGHT_LABELS[int(controls["weight"])] not in mine.get("detail", ""):
        return None
    better = next((c for c in cards if c.get("tag") == "better"), None)
    verdict = plain(panel.get("verdict", ""))
    name = verdict.split(":")[0].strip()
    if name not in GRADE_NAMES:
        return None
    mw = _card_win(mine)
    bw = _card_win(better) if better else None
    m = re.search(r"(loss risk|win chance) ([\d.]+)% vs ([\d.]+)% for the best", verdict)
    if m:                       # lopsided games: the verdict has both, to a decimal
        a, b = float(m.group(2)) / 100.0, float(m.group(3)) / 100.0
        mw, bw = (1.0 - a, 1.0 - b) if m.group(1) == "loss risk" else (a, b)
    if mw is None:
        return None
    odds = lambda c: {o["label"]: float(o["p"]) for o in c.get("outcomes") or []}   # noqa: E731
    g = Grade(name, mw, max(mw, bw if bw is not None else mw), float(mine.get("make", -1.0)), odds(mine))
    if better is not None:
        bname = better.get("name") or re.split(r"\s{2,}", plain(better.get("headline", "")))[0]
        g.best = {"name": bname, "kind": kind_of(bname), "make": float(better.get("make", -1.0)),
                  "odds": odds(better), "call": better.get("apply") or {}}
    m = re.search(r"Miss side:.*?<b>(.+?)</b>\s*would add \+([\d.]+)% win chance", panel.get("note") or "")
    if m:
        g.miss = (m.group(1), float(m.group(2)) / 100.0)
    m = re.search(r"This end you want: <b>(.+?)</b>", panel.get("subtitle") or "")
    g.goal = m.group(1) if m else ""
    d = panel.get("data") or {}
    if d:                       # exact numbers (coach.quiz_data), when the log has them
        g.mine_wp, g.best_wp = float(d.get("wp", g.mine_wp)), float(d.get("best_wp", g.best_wp))
        if g.best is not None and d.get("best_kind"):
            g.best["kind"] = d["best_kind"]
    return g


# ---------------------------------------------------------------- reading the log

@dataclass
class Attempt:
    """One throw of yours: what you set and asked before it, and how it went."""
    key: tuple                  # (end, shot), 0-based
    pre: dict | None            # the game state the stone was thrown in
    events: list                # L presses, hints, cards loaded, right-click targets, in order
    call: dict                  # the controls at delivery
    i: int                      # line in the log
    result: dict | None = None
    undone: bool = False        # taken back with Undo later


@dataclass
class Game:
    path: Path
    attempts: list = field(default_factory=list)
    kept: dict = field(default_factory=dict)        # (end, shot) -> the Attempt that counted
    ai_teams: set = field(default_factory=set)
    skills: list | None = None
    ends: dict = field(default_factory=dict)        # end -> (points [yellow, blue], hammer)
    totals: list | None = None
    over: bool = False
    undo_presses: int = 0
    undo_runs: list = field(default_factory=list)   # {"end", "from", "to", "n"}: stones taken back in one go
    ai_throws: int = 0
    ai_kept: int = 0
    no_tick: int = 0            # times you broke the no-tick rule
    index: int = 0              # which game of its log (0 = the first)
    drill: bool = False         # a drill session (Drills.command): positions set up by hand, not a game

    @property
    def me(self) -> int:
        return next((t for t in (0, 1) if t not in self.ai_teams), 0)

    @property
    def extra_throws(self) -> int:
        return len(self.attempts) - len(self.kept)

    @property
    def stamp(self) -> str:
        return self.path.stem.split("_", 1)[-1] + (f"-{self.index + 1}" if self.index else "")

    @property
    def page(self) -> Path:
        """Where this game's summary page goes: next to the log (a later game of the same log gets -2, -3)."""
        return self.path.with_name(self.path.stem + (f"-{self.index + 1}" if self.index else "") + ".summary.html")

    @property
    def date(self) -> str:
        s = self.stamp
        return f"{s[0:4]}-{s[4:6]}-{s[6:8]}" if len(s) >= 8 and s[:8].isdigit() else s


def scan_all(path: Path) -> list[Game]:
    """Walk a game log once; one Game per game played in it (a new game started without restarting
    the engine carries on in the same log). Stones follow the live engine's rule
    (server.Engine.note_state, review.load): the latest resting state before a delivery is the
    position it was thrown in, and an Undo drops that stone and the later ones of its end, so `kept`
    holds the throws that counted. Logs from before 2026-12-12 don't flag an Undo: there a state
    that steps back within an end is one."""
    games: list[Game] = []
    g = Game(path)
    pre: dict = {}
    delivered: set = set()
    ai_kept: set = set()
    open_ev: dict = {}
    pending: deque = deque()    # requests waiting for their panel: the engine answers them in order
    ui_key = cur_key = last_key = None
    run = None
    drill = False

    def close():
        g.ai_kept = len(ai_kept)
        g.index = len(games)
        g.drill = drill
        games.append(g)

    for i, line in enumerate(path.read_text().splitlines()):
        try:
            rec = json.loads(line)
            m, out = rec["msg"], rec.get("dir") == "out"
        except Exception:
            continue
        if out:
            drill = drill or bool(m.get("cmd") == "config" and m.get("drill_mode"))
            title = m.get("title", "")
            if (m.get("cmd") == "panel" and m.get("slot") == "coach" and pending
                    and not title.startswith(UNASKED_PANELS)):
                want = "L" if title.startswith("Your call") else "hint" if title.startswith("Best calls") else None
                ev, lst = pending.popleft()
                while want and pending and (ev is None or ev["kind"] != want):   # an answer went missing
                    if ev is not None and ev in lst:
                        lst.remove(ev)
                    ev, lst = pending.popleft()
                if ev is None:
                    pass                    # a request this summary doesn't follow (the cloud, a busy note)
                elif want == "L" == ev["kind"]:
                    ev["grade"] = parse_grade(m, ev.get("controls"))
                elif not (want == "hint" == ev["kind"]) and ev in lst:   # a busy note or an error: nothing was graded
                    lst.remove(ev)
            continue
        t = m.get("type")
        st = m.get("state") or {}
        if t in ("state", "turn", "ui") and st.get("started"):
            end, shot = st.get("end"), st.get("shot")
            flagged = "retake" in m
            if (t != "ui" and (end, shot) == (0, 0) and not m.get("retake")
                    and (g.over or g.ends or (last_key is not None and last_key[0] > 0) or (flagged and (0, 0) in delivered))):
                close()                     # a new game in the same log
                g = Game(path)
                pre, delivered, ai_kept, open_ev, pending = {}, set(), set(), {}, deque()
                ui_key = cur_key = last_key = run = None
            g.ai_teams |= set(st.get("ai_teams", []))
            g.skills = st.get("skills") or g.skills
            back = (t == "state" and not flagged and last_key is not None and isinstance(shot, int)
                    and last_key[0] == end and shot < last_key[1])
            if t == "state" and (m.get("retake") or back) and isinstance(shot, int):
                g.undo_presses += last_key[1] - shot if back else 1
                if run is not None and run["end"] == end:
                    run["to"], run["n"] = shot, run["from"] - shot + 1
                else:
                    run = {"end": end, "from": last_key[1] - 1 if back else shot, "to": shot, "n": last_key[1] - shot if back else 1}
                    g.undo_runs.append(run)
                for k in [k for k in g.kept if k[0] == end and k[1] >= shot]:
                    g.kept.pop(k).undone = True
                for d in (pre, open_ev):
                    for k in [k for k in d if k[0] == end and k[1] >= shot]:
                        del d[k]
                delivered -= {k for k in delivered if k[0] == end and k[1] >= shot}
                ai_kept -= {k for k in ai_kept if k[0] == end and k[1] >= shot}
            if t != "ui" and isinstance(shot, int):
                last_key = (end, shot)
            if isinstance(shot, int) and 0 <= shot <= 15 and not st.get("rocks_moving"):
                cur_key = (end, shot)
                if cur_key not in delivered:
                    pre[cur_key] = st
        if t == "ui":
            action = m.get("action")
            mine = st.get("team_to_throw", -1) >= 0 and st.get("team_to_throw") not in g.ai_teams
            ready = st.get("started") and not (st.get("rocks_moving") or st.get("end_complete") or st.get("game_over"))
            if action in ("lock_call", "hint") and mine and ready:
                ui_key = (st.get("end"), st.get("shot"))
                ev = {"kind": "L" if action == "lock_call" else "hint", "state": st, "i": i,
                      "controls": m.get("controls") or st.get("controls")}
                lst = open_ev.setdefault(ui_key, [])
                lst.append(ev)
                pending.append((ev, lst))
            elif action not in ("next_drill", "retry_drill"):   # (those two get no panel of their own)
                pending.append((None, None))
        elif t == "applied":                # a card was clicked: its call is now in the controls
            key = ui_key if ui_key is not None and ui_key not in delivered else cur_key
            if key is not None:
                open_ev.setdefault(key, []).append({"kind": "card", "name": m.get("name", ""), "call": m.get("call") or {}, "i": i})
        elif t == "intent":
            open_ev.setdefault((m["end"], m["shot"]), []).append({"kind": "intent", "xy": (m["x"], m["y"]), "i": i})
        elif t == "delivered":
            key = (m["end"], m["shot"])
            run = None
            delivered.add(key)
            if m.get("by") == "human":
                att = Attempt(key, pre.get(key), open_ev.pop(key, []), m["call"], i)
                g.attempts.append(att)
                g.kept[key] = att
            else:
                g.ai_throws += 1
                ai_kept.add(key)
        elif t == "shot_result":
            att = g.kept.get((m["end"], m["shot"]))
            if att is not None:
                att.result = m
        elif t == "end_result":
            g.ends[m["end"]] = (list(m["scores"]), m.get("hammer"))
            g.totals = list(m["totals"])
        elif t == "game_over":
            g.over, g.totals = True, list(m["totals"])
        elif t == "r7_violation" and m.get("offender") not in g.ai_teams:
            g.no_tick += 1
    close()
    return games


def scan(path: Path, index: int | None = None) -> Game:
    """One game of a log: number `index`, or the last one you threw stones in."""
    games = scan_all(path)
    if index is not None:
        return games[index]
    return next((g for g in reversed(games) if g.kept), games[-1])


# ---------------------------------------------------------------- your calls, read

@dataclass
class Hand:
    """A call as it sat in the controls, read the way the L panel reads it."""
    weight: int
    cw: bool
    broom: float                # on the tee line
    how: str                    # "L": graded with L · "throw": thrown without a grade
    read: object = None         # callread.Read
    line: float | None = None   # ft off the coach's broom for the read: - narrow, + wide (anchored reads)
    window: tuple | None = None  # multi-stone reads: (ft off the middle of the window, its width)
    dweight: float | None = None  # ft heavy (+) / light (-) of the weight the read needs (draw-type reads)
    blocked: bool = False       # even a perfect throw of the read runs into a stone on the way
    illegal: bool = False       # the 5-rock or no-tick rule would undo it
    grade: Grade | None = None

    @property
    def kind(self) -> str:
        return self.read.kind if self.read is not None else ("hit" if self.weight > C.TAP_MAX_INDEX else "draw")

    @property
    def name(self) -> str:
        if self.read is not None:
            return self.read.name
        return f"{'hit' if self.weight > C.TAP_MAX_INDEX else 'draw'} at {wlabel(self.weight)} (no clear target)"

    @property
    def family(self) -> str | None:
        """The broom / weight family, for reads lined up on a stone (or a right-click target)."""
        rd = self.read
        if rd is None or not (rd.exact or rd.stone >= 0 or rd.kind == "come-around" or rd.window is not None):
            return None
        return FAMILY.get(rd.kind)

    def same_setting(self, o: "Hand") -> bool:
        return self.weight == o.weight and self.cw == o.cw and abs(self.broom - o.broom) < SAME_BROOM

    @property
    def stones(self) -> set:
        rd = self.read
        if rd is None:
            return set()
        res = rd.window.res if rd.window is not None else None
        return ({rd.stone} | (set(res.out) | {res.first} if res is not None else set())) - {-1}

    def same_shot(self, o: "Hand") -> bool:
        """The same shot with another broom, weight or turn (not a different call). A hit and a
        double or runback on the same stone count as one shot: the broom moved a few inches."""
        a, b = self.read, o.read
        if a is None or b is None:
            return self.cw == o.cw and abs(self.broom - o.broom) < 0.5 and abs(self.weight - o.weight) <= 2
        ga, gb = group_of(a.kind), group_of(b.kind)
        if {ga, gb} <= {"hit", "multi"} and self.stones & o.stones:
            return True
        if ga != gb:
            return False
        if a.stone >= 0 or b.stone >= 0:
            return a.stone == b.stone
        return math.hypot(a.target[0] - b.target[0], a.target[1] - b.target[1]) < 1.5


class Reader:
    """Call reads without a search: one path table per ice and sweeper setting."""

    def __init__(self):
        self._pt: dict = {}

    def hand(self, ctrl: dict, st: dict | None, how: str, grade: Grade | None = None, intent=None) -> Hand:
        w, cw = int(ctrl["weight"]), ctrl.get("handle") == "CW"
        bx = C.tee_broom(ctrl)
        h = Hand(w, cw, bx, how, grade=grade)
        try:
            self._read(h, st, intent)
        except Exception:               # an old or partial state: the call is still counted, unread
            pass
        return h

    def _read(self, h: Hand, st: dict, intent):
        from .callread import HIT_KINDS, _rho, read_call
        from .paths import PathTable
        from .rules import delivered_index
        from .search import Situation
        sit = Situation.from_state(st)
        key = (sit.ice.curl_idx, sit.ice.hoghog_idx, sit.ice.split_idx, sit.ice.split_type,
               sit.skills[0].sweep, sit.skills[1].sweep)
        if key not in self._pt:
            self._pt[key] = PathTable(sit.params(), stride=4)
        pt = self._pt[key]
        alive = sit.alive.copy()
        alive[delivered_index(sit.shot, sit.hammer)] = False
        rd = read_call(pt, sit.params(), sit.pos, alive, sit.team, h.weight, h.cw, h.broom, intent,
                       shot=sit.shot, hammer=sit.hammer)
        if rd is None:
            return
        h.read = rd
        h.illegal = bool(rd.illegal or rd.no_tick)
        if rd.window is not None:
            h.window = (abs(h.broom - rd.window.centre), float(rd.window.width))
            return
        if not math.isfinite(rd.broom) or rd.kind in ("double", "triple", "runback"):
            return
        db = h.broom - rd.broom
        narrow = abs(h.broom - rd.target[0]) < abs(rd.broom - rd.target[0])
        h.line = -abs(db) if narrow else abs(db)
        hit = rd.kind in HIT_KINDS
        if not hit and rd.weight >= 0:
            h.dweight = C.DF[h.weight] - C.DF[rd.weight]
        ign = (rd.stone,) if rd.stone >= 0 else ()
        until = _rho(rd.target) - (0.5 if hit else 0.6)
        h.blocked = pt.first_blocker(h.weight if hit else rd.weight, h.cw, rd.broom, sit.pos, alive,
                                     ignore=ign, until_rho=until) >= 0


def same_position(a: dict | None, b: dict | None) -> bool:
    """Two game states with the same stones in play, in the same places (an Undo puts them back)."""
    if a is None or b is None:
        return False
    from .physics import Position
    p, q = Position.from_state(a), Position.from_state(b)
    if (p.alive != q.alive).any() or a.get("totals") != b.get("totals"):
        return False
    return not p.alive.any() or float(abs(p.pos[p.alive] - q.pos[p.alive]).max()) < 0.05


@dataclass
class Decision:
    """One stone of yours that counted."""
    game: str
    end: int
    shot: int
    hammer: bool                # you had the hammer
    diff: int                   # your score minus theirs before the end
    first: Hand | None          # your own call: the first one set, before the coach showed an answer
    thrown: Hand
    source: str                 # native | card (an AI card, as loaded) | card+ (a card, then changed)
    change: str                 # native throws: first (thrown as first set) | tuned | switched | unseen
    card: str = ""              # the card's name
    asked_first: bool = False   # the hint or a card came before any call of your own
    n_l: int = 0
    hints: int = 0
    retakes: int = 0            # earlier throws of this stone, in this position, taken back
    retake_changed: bool = False
    thrown_loss: float | None = None    # win chance given up by what you threw, where the coach graded it
    result: dict | None = None
    trail: list = field(default_factory=list)   # every call you had graded on this stone, in order, then the throw

    dated: bool = False         # say which game in `where` (rules across several games)

    @property
    def where(self) -> str:
        day = f"{self.game[4:6]}/{self.game[6:8]} " if self.dated and self.game[:8].isdigit() else ""
        return f"{day}End {self.end + 1}, stone {self.shot + 1}"

    @property
    def phase(self) -> str:
        return next(p for p, _, lo, hi in PHASES if lo <= self.shot <= hi)

    @property
    def g(self) -> Grade | None:
        """The coach's grade of your own first call."""
        return self.first.grade if self.first is not None else None


def decisions(g: Game, reader: Reader | None = None) -> list[Decision]:
    from .rules import thrower
    reader = reader or Reader()
    out = []
    for key in sorted(g.kept):
        A = g.kept[key]
        if A.pre is None:
            continue
        st = A.pre
        me = thrower(int(st["shot"]), int(st["hammer"]))
        earlier = [a for a in g.attempts if a.key == key and a.undone and a.i < A.i and same_position(a.pre, st)]
        first, asked, carded, hands, n_l, hints, intent = None, False, False, [], 0, 0, None
        card, trail = None, []
        for a in earlier + [A]:
            last = a is A
            if last:
                hands, card, intent = [], None, None      # what led to the throw that counted
            for ev in a.events:
                if ev["kind"] == "intent":
                    intent = ev["xy"]
                elif ev["kind"] == "hint":
                    hints += 1
                    asked = asked or first is None
                elif ev["kind"] == "card":
                    carded = True
                    asked = asked or first is None
                    card = ev
                elif ev["kind"] == "L" and ev.get("controls"):
                    n_l += 1
                    h = reader.hand(ev["controls"], ev["state"], "L", ev.get("grade"), intent)
                    if first is None and not asked:
                        first = h
                    hands.append(h)
                    trail.append(h)
            t = reader.hand(a.call, a.pre, "throw", intent=intent)
            if first is None and not asked and not carded:
                first = t
        thrown = t
        graded = next((h for h in reversed(hands) if h.same_setting(thrown) and h.grade is not None), None)
        thrown.grade = graded.grade if graded is not None else None
        source, loss = "native", thrown.grade.loss if thrown.grade is not None else None
        if card is not None:
            cc = card["call"]
            cb, cwt, ccw = float(cc.get("broom_x", 99.0)), int(cc.get("weight", -1)), cc.get("handle") == "CW"
            if cwt == thrown.weight and ccw == thrown.cw and abs(cb - thrown.broom) < SAME_BROOM:
                source, loss = "card", 0.0 if loss is None else loss
            elif ccw == thrown.cw and abs(cwt - thrown.weight) <= 2 and abs(cb - thrown.broom) < 0.75:
                source = "card+"
        if first is thrown or (first is not None and first.same_setting(thrown)):
            change = "first"
            if loss is None and first is not None and first.grade is not None:
                loss = first.grade.loss
        elif first is None:
            change = "unseen"
        else:
            change = "tuned" if first.same_shot(thrown) else "switched"
        tot = st.get("totals") or [0, 0]
        out.append(Decision(g.stamp, key[0], key[1], int(st["hammer"]) == me, int(tot[me]) - int(tot[1 - me]),
                            first, thrown, source, change, card["name"] if card and source != "native" else "",
                            asked, n_l, hints, len(earlier),
                            any(int(a.call["weight"]) != thrown.weight or (a.call.get("handle") == "CW") != thrown.cw
                                or abs(C.tee_broom(a.call) - thrown.broom) >= SAME_BROOM for a in earlier),
                            loss, A.result, trail + [thrown]))
    return out


# ---------------------------------------------------------------- patterns and rules

@dataclass
class Rule:
    score: float
    tag: str
    title: str
    body: str
    examples: list = field(default_factory=list)


def _mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def _example(d: Decision) -> str:
    g = d.g
    return (f"{d.where}: {d.first.name} → {g.best['name']} ({pc(g.loss, 1 if g.loss < 0.1 else 0)})"
            if g is not None and g.best else f"{d.where}: {d.first.name}")


def _reasons(items: list[Decision]) -> str:
    """Why the coach's calls were better, from the numbers on the cards (averages over the group)."""
    mk = [(d.g.best["make"], d.g.mine_make) for d in items if d.g.best["make"] >= 0 and d.g.mine_make >= 0]
    parts = []
    if mk and _mean(b - m for b, m in mk) >= 0.08:
        parts.append(f"were easier to make ({pc(_mean(b for b, _ in mk))} vs {pc(_mean(m for _, m in mk))} on average)")
    for good in (False, True):
        vals = []
        for d in items:
            lab = GOOD_BAD[d.hammer][0 if good else 1]
            if lab in d.g.mine_odds and lab in d.g.best["odds"]:
                vals.append((d.g.best["odds"][lab], d.g.mine_odds[lab]))
        if len(vals) < max(2, len(items) // 2):
            continue
        diff = _mean(b - m for b, m in vals)
        if good and diff >= 0.04:
            parts.append(f"gave more chances at a good end (score 2+ or steal: {pc(_mean(b for b, _ in vals))} vs {pc(_mean(m for _, m in vals))})")
        if not good and diff <= -0.04:
            parts.append(f"carried less risk of a bad end (stolen or giving up 2+: {pc(_mean(b for b, _ in vals))} vs {pc(_mean(m for _, m in vals))})")
    return ("The better calls " + " and ".join(parts[:2]) + ".") if parts else ""


def choice_pairs(ds: list[Decision]) -> list[tuple]:
    """(your type, the coach's type) -> the costly first calls of that pair, most win chance first."""
    pairs: dict = {}
    for d in ds:
        if d.g is not None and d.g.costly:
            pairs.setdefault((group_of(d.first.kind), group_of(d.g.best["kind"])), []).append(d)
    return sorted(pairs.items(), key=lambda kv: -sum(d.g.loss for d in kv[1]))


def line_stats(ds: list[Decision]) -> list[dict]:
    """Per family: your first broom against the coach's for the same call, and what you threw."""
    fams: dict = {}
    far: Counter = Counter()
    for d in ds:
        f = d.first
        if f is None or f.family is None or f.line is None:
            continue
        if abs(f.line) > LINE_FAR:          # probably another target than the one it reads as
            far[f.family] += 1
            continue
        fams.setdefault(f.family, []).append(d)
    out = []
    for fam, items in fams.items():
        errs = [d.first.line for d in items]
        off = [e for e in errs if abs(e) >= ON_LINE]
        tuned = [d for d in items if d.source == "native" and d.change in ("first", "tuned") and d.thrown.line is not None]
        out.append({"family": fam, "n": len(items), "narrow": sum(1 for e in off if e < 0), "wide": sum(1 for e in off if e > 0),
                    "on": len(errs) - len(off), "avg_off": _mean(abs(e) for e in off),
                    "avg_abs": _mean(abs(e) for e in errs), "thrown_abs": _mean(abs(d.thrown.line) for d in tuned),
                    "n_thrown": len(tuned),
                    "moved": sum(1 for d in tuned if d.change == "tuned" and abs(d.thrown.line) < abs(d.first.line) - STEP),
                    "far": far[fam], "items": items})
    return sorted(out, key=lambda r: -r["n"])


def adjust_stats(ds: list[Decision]) -> dict:
    """How you moved your own call after the coach's read: every re-set of the broom or the weight
    between two grades (or the last grade and the throw) of the same shot, on stones you threw on
    your own call. A broom move counts as toward the coach's line when it ends closer to it."""
    steps = toward = away = other = 0
    stones, weights = [], []
    for d in ds:
        if d.source != "native":
            continue
        moved = False
        for a, b in zip(d.trail, d.trail[1:]):
            if not a.same_shot(b):
                continue
            if a.weight != b.weight:
                weights.append((d, a, b))
            if abs(a.broom - b.broom) < SAME_BROOM and a.cw == b.cw:
                continue
            if a.name != b.name or a.line is None or b.line is None:
                other += 1                  # the same stone played another way (a roll, the other turn, a double)
                continue
            steps, moved = steps + 1, True
            toward += abs(b.line) < abs(a.line) - STEP
            away += abs(b.line) > abs(a.line) + STEP
        if (moved and d.first is not None and d.first.line is not None and d.thrown.line is not None
                and d.first.name == d.thrown.name):
            stones.append(d)
    return {"steps": steps, "toward": toward, "away": away, "other": other, "stones": stones, "weights": weights,
            "first_abs": _mean(abs(d.first.line) for d in stones), "thrown_abs": _mean(abs(d.thrown.line) for d in stones)}


def weight_stats(ds: list[Decision]) -> dict:
    draws = [d for d in ds if d.first is not None and d.first.family is not None and d.first.dweight is not None]
    heavy = [d for d in draws if d.first.dweight > 0.5]
    light = [d for d in draws if d.first.dweight < -0.5]
    hits = Counter(hit_class(d.first.weight) for d in ds
                   if d.first is not None and group_of(d.first.kind) in ("hit", "multi") and d.first.weight > C.TAP_MAX_INDEX)
    coach_hits = Counter(hit_class(int(d.g.best["call"]["weight"])) for d in ds
                         if d.g is not None and d.g.best and d.g.best["call"].get("weight") is not None
                         and group_of(d.g.best["kind"]) in ("hit", "multi"))
    # the same stone and the same type of shot, at another weight class, was the better call
    # (a hit against a tap-back is a different type of shot: choice_pairs has those)
    lighter, heavier = [], []
    for d in ds:
        g, f = d.g, d.first
        if g is None or not g.costly or f is None or f.read is None or f.read.stone < 0:
            continue
        bw = g.best["call"].get("weight")
        if bw is None or f.weight <= C.DRAW_MAX_INDEX or group_of(f.kind) != group_of(g.best["kind"]):
            continue
        if stone_label(f.read.stone) not in g.best["name"] or hit_class(int(bw)) == hit_class(f.weight):
            continue
        (lighter if int(bw) < f.weight else heavier).append(d)
    made: dict = {}
    for d in ds:
        if (d.g is not None and d.g.mine_make >= 0 and group_of(d.first.kind) == "hit"
                and d.first.weight > C.TAP_MAX_INDEX and d.first.window is None):
            made.setdefault(hit_class(d.first.weight), []).append(d.g.mine_make)
    return {"draws": draws, "heavy": heavy, "light": light, "hits": hits, "coach_hits": coach_hits,
            "lighter": lighter, "heavier": heavier, "made": {k: _mean(v) for k, v in made.items()}}


def miss_sides(ds: list[Decision]) -> list[tuple]:
    """(type of shot, miss side the coach preferred) -> [(decision, gain)], from your graded own calls."""
    sides: dict = {}
    for d in ds:
        if d.g is not None and d.g.miss is not None:
            sides.setdefault((group_of(d.first.kind), d.g.miss[0]), []).append((d, d.g.miss[1]))
    return sorted(sides.items(), key=lambda kv: -sum(x for _, x in kv[1]))


def when_stats(ds: list[Decision]) -> list[dict]:
    rows = []
    for ham in (True, False):
        for ph, label, _, _ in PHASES:
            items = [d for d in ds if d.g is not None and d.hammer == ham and d.phase == ph]
            if items:
                rows.append({"hammer": ham, "phase": ph, "label": f"{'With' if ham else 'Without'} the hammer, {label}",
                             "n": len(items), "loss": sum(d.g.loss for d in items),
                             "costly": [d for d in items if d.g.costly]})
    return rows


def rules(ds: list[Decision], top: int = 6) -> list[Rule]:
    """Rules for calling better, from what repeats in your own first calls. Each one needs the
    pattern at least twice (or one call that cost 7%+), so a single odd stone makes no rule."""
    out: list[Rule] = []
    graded = [d for d in ds if d.g is not None]
    total = sum(d.g.loss for d in graded)
    # the type of shot
    for (mine, best), items in choice_pairs(ds):
        loss = sum(d.g.loss for d in items)
        if len(items) < 2 and loss < 0.07:
            continue
        a, b = WORD[mine], WORD[best]
        ex = [_example(d) for d in sorted(items, key=lambda d: -d.g.loss)[:3]]
        why = _reasons(items)
        n = len(items)
        if mine == best:
            title = f"Right idea, better {a[0]} available"
            body = (f"{n} of your own first calls {'was a' if n == 1 else 'were'} {a[0] if n == 1 else a[1]} where the coach "
                    f"had another {a[0]} ahead (a different stone, spot or turn): {pts(loss)} of win chance in all. {why} "
                    f"Before you set the broom, run through every {a[0]} on the sheet, both turns.")
        else:
            title = f"Look for the {b[0]} before you call the {a[0]}"
            body = (f"{n} of your own first calls {'was a' if n == 1 else 'were'} {a[0] if n == 1 else a[1]} where the coach "
                    f"had a {b[0]} ahead: {pts(loss)} of win chance in all. {why}")
        out.append(Rule(100 * loss, "choice", title, body.strip(), ex))
    # where in the end
    rows = when_stats(ds)
    if rows and total >= 0.04:
        w = max(rows, key=lambda r: r["loss"])
        rest_n = len(graded) - w["n"]
        rest = (total - w["loss"]) / rest_n if rest_n else 0.0
        if w["n"] >= 3 and w["loss"] >= 0.4 * total and w["loss"] / w["n"] >= 1.5 * rest:
            bests = Counter(group_of(d.g.best["kind"]) for d in w["costly"])
            most = f" The coach's better call there was most often a {WORD[bests.most_common(1)[0][0]][0]}." if bests else ""
            out.append(Rule(60 * w["loss"], "when", f"Take longer {w['label'][0].lower() + w['label'][1:]}",
                            f"{pts(w['loss']).split()[0]} of the {pts(total)} of win chance your own first calls gave up came "
                            f"there: {w['n']} calls at {pc(w['loss'] / w['n'], 1)} each, against {pc(rest, 1)} a call in the rest "
                            f"of the game.{most}",
                            [_example(d) for d in sorted(w["costly"], key=lambda d: -d.g.loss)[:3]]))
    # the broom
    for r in line_stats(ds):
        off = r["narrow"] + r["wide"]
        if off < 3 or r["n"] < 6:
            continue
        side = "narrow" if r["narrow"] >= r["wide"] else "wide"
        k, other = r[side], off - r[side]
        sign = -1 if side == "narrow" else 1
        side_avg = _mean(abs(d.first.line) for d in r["items"] if sign * d.first.line >= ON_LINE)
        fam = r["family"].lower()
        if 3 * k >= 2 * off and k >= 4 and 5 * k >= 2 * r["n"]:
            title = f"Give your {fam} a little {'more' if side == 'narrow' else 'less'} ice"
            body = (f"Your first broom was too {side} ({'not enough' if side == 'narrow' else 'too much'} ice) on {k} of "
                    f"{r['n']}, by {inches(side_avg)} on average"
                    + (f", and too {'wide' if side == 'narrow' else 'narrow'} on {other}" if other else "") + ". "
                    + (("With too much ice the stone stays open instead of finishing behind the guard. "
                        if side == "wide" else "With too little ice the stone can clip the guard on the way in. ")
                       if fam == "come-arounds" else "")
                    + f"Set the broom a couple of inches {'wider' if side == 'narrow' else 'tighter'} than your eye says.")
        elif 2 * off >= r["n"] and r["avg_off"] >= 2.5 / 12:
            title = f"Check the broom on your {fam}"
            body = (f"Your first broom was off the coach's line on {off} of {r['n']} ({r['narrow']} too narrow, {r['wide']} too "
                    f"wide), by {inches(r['avg_off'])} on average. They miss both ways, so press L before you throw these.")
        else:
            continue
        ex = [f"{d.where}: {d.first.name}, {inches(d.first.line)} too {'narrow' if d.first.line < 0 else 'wide'}"
              for d in sorted(r["items"], key=lambda d: -sign * d.first.line)[:3]]
        out.append(Rule(off * 12 * r["avg_off"] * 0.15, "line", title, body, ex))
    # the weight
    ws = weight_stats(ds)
    for side, items in (("heavy", ws["heavy"]), ("light", ws["light"])):
        n_off = len(ws["heavy"]) + len(ws["light"])
        if len(items) >= 3 and len(items) >= 0.7 * n_off:
            fams = Counter(d.first.family for d in items).most_common(1)[0][0].lower()
            out.append(Rule(0.8 * len(items), "weight", f"Call your draws around stones {'lighter' if side == 'heavy' else 'heavier'}",
                            f"On {len(items)} of {len(ws['draws'])} first calls lined up on a stone (mostly {fams}) your weight was "
                            f"{_mean(abs(d.first.dweight) for d in items):.0f} ft too {side} for where the call wanted the stone.",
                            [f"{d.where}: {d.first.name}, {wlabel(d.first.weight)} where it needed {wlabel(d.first.read.weight)}"
                             for d in items[:3]]))
    for side, items in (("lighter", ws["lighter"]), ("heavier", ws["heavier"])):
        if len(items) >= 2:
            loss = sum(d.g.loss for d in items)
            out.append(Rule(100 * loss + len(items), "weight", f"Throw it {side}: same stone, {'less' if side == 'lighter' else 'more'} weight",
                            f"{len(items)} times the coach's better call played the same stone at {side} weight than yours: "
                            f"{pts(loss)} of win chance in all. {_reasons(items)}".strip(),
                            [f"{d.where}: {d.first.name} at {wlabel(d.first.weight)} → {d.g.best['name']}" for d in items[:3]]))
    # the miss side: one that keeps coming up for a type of shot, or just how often there was a better one
    sides = miss_sides(ds)
    n_miss = sum(len(items) for _, items in sides)
    named = False
    for (grp, side), items in sides[:2]:
        of_grp = sum(len(it) for (g2, _), it in sides if g2 == grp)
        if len(items) >= 3 and 5 * len(items) >= 3 * of_grp:
            named = True
            out.append(Rule(100 * sum(x for _, x in items), "miss", f"On {WORD[grp][1]}, set the miss side to {side}",
                            f"On {len(items)} of your own {WORD[grp][1]} the coach said missing {side} was worth more with the "
                            f"same call: +{pc(_mean(x for _, x in items), 1)} win chance each time (the Tol. buttons under Shot Call).",
                            [f"{d.where}: {d.first.name}" for d, _ in items[:3]]))
    if not named and n_miss >= 5:
        gains = [x for _, items in sides for _, x in items]
        out.append(Rule(60 * sum(gains), "miss", "Pick your miss side on purpose",
                        f"On {n_miss} of your own calls another miss side was worth more with the same call, "
                        f"+{pc(_mean(gains), 1)} win chance each. No one side kept coming up, so ask it every stone: which "
                        f"miss hurts least, short or long, inside or outside? Then set the Tol. buttons under Shot Call.",
                        [f"{d.where}: {d.first.name}, better {side}" for (_, side), items in sides[:3] for d, _ in items[:1]]))
    # the path, the free-guard rules, the percentages
    blocked = [d for d in ds if d.first is not None and d.first.blocked and (d.g is None or d.g.costly)]
    if len(blocked) >= 2:
        out.append(Rule(1.0 * len(blocked), "path", "Check the path before you set the broom",
                        f"{len(blocked)} of your own first calls ran into a stone on the way even when thrown perfectly, and "
                        f"the coach had a better call. Look down the line from the hack first; the other turn is often open.",
                        [f"{d.where}: {d.first.name}" for d in blocked[:3]]))
    illegal = [d for d in ds if d.first is not None and d.first.illegal]
    if illegal:
        out.append(Rule(3.0 * len(illegal), "rules", "Before the 6th stone, leave their guards where they are",
                        f"{len(illegal)} of your own first calls would have been undone by the 5-rock or no-tick rule "
                        f"(a guard knocked out, or a centre-line guard moved off the line).",
                        [f"{d.where}: {d.first.name}" for d in illegal[:3]]))
    costly = [d for d in graded if d.g.costly and d.g.best["make"] >= 0 and d.g.mine_make >= 0]
    easier = [d for d in costly if d.g.best["make"] - d.g.mine_make >= 0.10]
    if len(easier) >= 3 and len(easier) >= 0.6 * len(costly):
        out.append(Rule(0.7 * len(easier), "odds", "When two calls look close, take the one you make more often",
                        f"On {len(easier)} of the {len(costly)} first calls the coach marked down, its call was also the easier "
                        f"shot: {pc(_mean(d.g.best['make'] for d in easier))} made against {pc(_mean(d.g.mine_make for d in easier))} "
                        f"for yours, at your team's skill.",
                        [_example(d) for d in sorted(easier, key=lambda d: d.g.mine_make - d.g.best["make"])[:3]]))
    out.sort(key=lambda r: -r.score)
    kept, per = [], Counter()
    for r in out:
        if per[r.tag] < 2 and len(kept) < top:
            kept.append(r)
            per[r.tag] += 1
    return kept


def tally(ds: list[Decision]) -> dict:
    """The counts the page shows: your own calls against what you threw."""
    graded = [d for d in ds if d.g is not None]
    known = [d for d in ds if d.thrown_loss is not None]
    both = [d for d in ds if d.g is not None and d.thrown_loss is not None]
    src = Counter(d.source for d in ds)
    chg = Counter(d.change for d in ds if d.source == "native")
    mix = Counter(group_of(d.first.kind) for d in ds if d.first is not None)
    coach_mix = Counter(group_of(d.g.best["kind"]) if d.g.costly else group_of(d.first.kind) for d in graded)
    return {"n": len(ds), "graded": len(graded), "first_loss": sum(d.g.loss for d in graded),
            "first_grades": Counter(d.g.name for d in graded),
            "thrown_known": len(known), "thrown_loss": sum(d.thrown_loss for d in known),
            "saved": sum(d.g.loss - d.thrown_loss for d in both), "n_both": len(both),
            "source": src, "change": chg, "asked_first": sum(1 for d in ds if d.asked_first),
            "no_l": sum(1 for d in ds if d.n_l == 0 and d.source == "native"),
            "mix": mix, "coach_mix": coach_mix, "n_l": sum(d.n_l for d in ds), "hints": sum(d.hints for d in ds),
            "retaken": [d for d in ds if d.retakes]}


def execution(ds: list[Decision]) -> dict:
    """How the throws left the hand against the call (the game's dice at your team's skill)."""
    line, draw = [], []
    for d in ds:
        r = d.result or {}
        att, thr = r.get("attempted"), r.get("thrown")
        if not att or not thr:
            continue
        line.append(abs(float(thr["broom_x"]) - C.tee_broom(att)))
        if d.thrown.weight <= C.DRAW_MAX_INDEX:
            draw.append(float(thr["distance"]) - float(att["distance"]))
    return {"n": len(line), "line": statistics.median(line) if line else 0.0, "draws": len(draw),
            "draw_abs": statistics.median(abs(x) for x in draw) if draw else 0.0,
            "heavy": sum(1 for x in draw if x > 0.25), "light": sum(1 for x in draw if x < -0.25)}


# ---------------------------------------------------------------- the page

CSS = """
:root{--bg:#f6f8fa;--fg:#1f2328;--mut:#59636e;--card:#fff;--line:#d0d7de;--accent:#0969da;--chip:#eef1f4}
@media (prefers-color-scheme: dark){:root{--bg:#0d1117;--fg:#e6edf3;--mut:#8b949e;--card:#161b22;--line:#30363d;--accent:#79c0ff;--chip:#21262d}}
*{box-sizing:border-box}
body{background:var(--bg);color:var(--fg);font:15px/1.5 -apple-system,system-ui,sans-serif;margin:0;padding:24px 16px}
main{max-width:1000px;margin:auto} h1{font-size:24px;margin:0 0 2px} h2{font-size:17px;margin:0 0 10px}
.mut{color:var(--mut)} .small{font-size:13px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px;margin:14px 0;overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14px} td,th{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}
th{color:var(--mut);font-weight:600;font-size:12px} tr:last-child td{border-bottom:0}
.g{display:inline-block;padding:1px 8px;border-radius:10px;color:#0d1117;font-weight:600;font-size:12px;white-space:nowrap}
.tag{display:inline-block;padding:1px 8px;border-radius:10px;background:var(--chip);font-size:12px;white-space:nowrap}
.ai{background:#ddf4ff;color:#0550ae} @media (prefers-color-scheme: dark){.ai{background:#0c2d6b;color:#a5d6ff}}
ol.rules{margin:0;padding-left:22px} ol.rules li{margin:0 0 14px} ol.rules li:last-child{margin-bottom:0}
.rt{font-weight:650;font-size:16px} .ex{color:var(--mut);font-size:13px;margin-top:3px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}
.tile{border:1px solid var(--line);border-radius:8px;padding:10px 12px} .tile b{display:block;font-size:22px;line-height:1.2}
.score td,.score th{text-align:center;padding:4px 9px} .score td:first-child,.score th:first-child{text-align:left}
ul{margin:6px 0 0;padding-left:20px} li{margin:3px 0}
"""


def e(s) -> str:
    return html.escape(str(s))


def chip(name: str, extra: str = "") -> str:
    return f'<span class="g" style="background:{GRADE_COLOR.get(name, "#8b949e")}">{e(name)}{e(extra)}</span>'


def rules_html(rs: list[Rule], empty: str) -> str:
    if not rs:
        return f'<div class="mut">{e(empty)}</div>'
    items = "".join(f'<li><div class="rt">{e(r.title)}</div><div>{e(r.body)}</div>'
                    + (f'<div class="ex">{" · ".join(e(x) for x in r.examples)}</div>' if r.examples else "") + "</li>"
                    for r in rs)
    return f'<ol class="rules">{items}</ol>'


def _mix_line(c: Counter) -> str:
    n = sum(c.values()) or 1
    return ", ".join(f"{WORD[k][1]} {pc(v / n)}" for k, v in c.most_common())


def _score_table(g: Game) -> str:
    if not g.ends:
        return ""
    ends = sorted(g.ends)
    me = g.me
    names = {me: "You", 1 - me: "AI"}
    head = "".join(f"<th>{k + 1}</th>" for k in ends) + "<th>Total</th>"
    rows = ""
    for t in (me, 1 - me):
        cells = "".join(f"<td>{g.ends[k][0][t]}{'<sup class=mut>H</sup>' if g.ends[k][1] == t else ''}</td>" for k in ends)
        rows += f"<tr><td>{names[t]} ({'Yellow' if t == 0 else 'Blue'})</td>{cells}<td><b>{(g.totals or [0, 0])[t]}</b></td></tr>"
    return f'<table class="score"><tr><th>End</th>{head}</tr>{rows}</table><div class="mut small">H = had the hammer</div>'


def _undo_html(g: Game, ds: list[Decision]) -> str:
    if not g.undo_presses:
        return '<div class="mut">No Undo this game: every stone counted the first time.</div>'
    replays = [r for r in g.undo_runs if r["n"] >= 3]
    mine_extra, ai_extra = g.extra_throws, g.ai_throws - g.ai_kept
    lines = [f"<b>{g.undo_presses}</b> Undo presses. <b>{mine_extra}</b> of your stones were thrown again"
             + (f", and the AI had to throw <b>{ai_extra}</b> of its stones again (new dice for it too)." if ai_extra else ".")]
    for r in replays:
        lines.append(f"End {r['end'] + 1} was replayed from stone {r['to'] + 1} after reaching stone {r['from'] + 1} "
                     f"({r['n']} stones taken back in one go).")
    same = [d for d in ds if d.retakes and not d.retake_changed]
    changed = [d for d in ds if d.retakes and d.retake_changed]
    if same:
        lines.append(f"Same call, new throw on {len(same)} stone{'s' if len(same) != 1 else ''}: "
                     + ", ".join(f"{d.where.replace('End ', 'E').replace(', stone ', ' S')}" + (f" ×{d.retakes}" if d.retakes > 1 else "") for d in same) + ".")
    if changed:
        lines.append(f"A different call after seeing the first one play out on {len(changed)}: "
                     + ", ".join(d.where.replace('End ', 'E').replace(', stone ', ' S') + (f" ×{d.retakes}" if d.retakes > 1 else "")
                                 for d in changed) + ".")
    lines.append('<span class="mut">Your own call on a retaken stone is still the first one you set in that position; '
                 'the throw that counts is the last.</span>')
    return "<ul>" + "".join(f"<li>{x}</li>" for x in lines) + "</ul>"


def _adjust_html(ds: list[Decision]) -> str:
    """How you moved your own broom after a read: the part of your thrown call that is the coach's."""
    ad = adjust_stats(ds)
    if not (ad["steps"] or ad["other"]):
        return '<p class="mut">You never re-set the broom of your own call between a grade and the throw.</p>'
    n = len(ad["stones"])
    level = ad["steps"] - ad["toward"] - ad["away"]
    txt = f"<b>After the coach's read</b> you re-set the broom of your own call {ad['steps'] + ad['other']} times. "
    if ad["steps"]:
        txt += (f"{ad['steps']} kept the same shot: {ad['toward']} moved toward the coach's line, {ad['away']} away from it"
                + (f", {level} stayed as far off" if level else "") + ". ")
    if ad["other"]:
        txt += f"{ad['other']} changed how the stone is played (a roll, the other turn, a double). "
    if n:
        txt += (f"On the {n} stone{'s' if n != 1 else ''} where you kept the shot, your own broom started {inches(ad['first_abs'])} "
                f"off on average and was thrown {inches(ad['thrown_abs'])} off: that part of the call came from the coach's read.")
    return f"<p>{txt}</p>"


def _line_html(ds: list[Decision]) -> str:
    rows = line_stats(ds)
    if not rows:
        return '<div class="mut">No calls lined up on a stone to check.</div>'
    trs = ""
    for r in rows:
        after = f"{inches(r['thrown_abs'])} ({r['n_thrown']})" if r["n_thrown"] else "–"
        trs += (f"<tr><td>{e(r['family'])}</td><td>{r['n']}</td><td>{r['on']}</td><td>{r['narrow']}</td><td>{r['wide']}</td>"
                f"<td>{inches(r['avg_abs'])}</td><td>{after}</td><td>{r['moved']}</td></tr>")
    far = sum(r["far"] for r in rows)
    return ('<table><tr><th>Your own first calls</th><th>Calls</th><th>On the line</th><th>Too narrow</th><th>Too wide</th>'
            '<th>Average miss</th><th>As thrown</th><th>Moved to the coach\'s line</th></tr>' + trs + "</table>"
            + _adjust_html(ds) +
            f'<div class="mut small">Against the broom the coach reads for the same call, same turn and weight. On the line = within '
            f'{inches(ON_LINE)}. Narrow = not enough ice, wide = too much. Only calls lined up on a stone can be checked '
            f'(an open draw is wherever your broom puts it). As thrown = your own calls as they left your hand, with the number of '
            f'calls in brackets.'
            + (f" {far} more first call{'s' if far != 1 else ''} sat over {inches(LINE_FAR)} from the line of the call "
               f"{'they' if far != 1 else 'it'} read as, so the target was probably another one: left out." if far else "")
            + "</div>")


def _weight_html(ds: list[Decision]) -> str:
    ws = weight_stats(ds)
    lines = []
    n = len(ws["draws"])
    if n:
        ok = n - len(ws["heavy"]) - len(ws["light"])
        lines.append(f"<b>Draw weight</b> on calls lined up on a stone (come-arounds, freezes, cover guards): right on {ok} of {n}"
                     + (f", too heavy on {len(ws['heavy'])} (by {_mean(d.first.dweight for d in ws['heavy']):.0f} ft)" if ws["heavy"] else "")
                     + (f", too light on {len(ws['light'])} (by {_mean(-d.first.dweight for d in ws['light']):.0f} ft)" if ws["light"] else "") + ".")
    if ws["hits"]:
        mine = ", ".join(f"{k} {v}" + (f" (made {pc(ws['made'][k])} of the time)" if k in ws["made"] else "")
                         for k, v in ws["hits"].most_common())
        lines.append(f"<b>Hit weight</b> on your own first calls: {e(mine)}."
                     + (f" When the coach preferred a hit of its own: {e(', '.join(f'{k} {v}' for k, v in ws['coach_hits'].most_common()))}."
                        if ws["coach_hits"] else "")
                     + (" The coach never had the same hit at another weight ahead of yours, so your hit weights cost nothing."
                        if not (ws["lighter"] or ws["heavier"]) else ""))
    for side, items in (("lighter", ws["lighter"]), ("heavier", ws["heavier"])):
        if items:
            lines.append(f"The coach played the same stone <b>{side}</b> than you on {len(items)}: "
                         + "; ".join(e(f"{d.where}: {wlabel(d.first.weight)} → {d.g.best['name']}") for d in items[:4]) + ".")
    wsteps = adjust_stats(ds)["weights"]
    if wsteps:
        down = sum(1 for _, a, b in wsteps if b.weight < a.weight)
        lines.append(f"<b>After the coach's read</b> you changed the weight of your own call {len(wsteps)} times "
                     f"({down} lighter, {len(wsteps) - down} heavier): "
                     + "; ".join(e(f"{d.where}: {wlabel(a.weight)} → {wlabel(b.weight)}") for d, a, b in wsteps[:5]) + ".")
    ex = execution(ds)
    if ex["n"]:
        lines.append(f'<span class="mut">The throws themselves (the game\'s dice at your team\'s skill, plus your sweeping): half missed the '
                     f"broom by more than {inches(ex['line'])}"
                     + (f"; draws left the hand {ex['heavy']} heavy and {ex['light']} light (light is the game's own miss side for "
                        f"draws, so they can be swept), half by more than {ex['draw_abs']:.0f} ft" if ex["draws"] else "")
                     + ". A call whose window is much narrower than that is a low-percentage call.</span>")
    return "<ul>" + "".join(f"<li>{x}</li>" for x in lines) + "</ul>" if lines else '<div class="mut">Nothing to compare.</div>'


SRC_TAG = {"native": '<span class="tag">yours</span>', "card": '<span class="tag ai">AI card</span>',
           "card+": '<span class="tag ai">AI card, changed</span>'}
CHANGE_WORDS = {"first": "as first set", "tuned": "same shot, broom or weight moved", "switched": "a different shot",
                "unseen": "after the coach's answer"}


def _hand_line(h: Hand) -> str:
    bits = []
    if h.window is not None:
        bits.append(f"{inches(h.window[1])} window")
    elif h.line is not None and h.family is not None:
        bits.append("broom on the line" if abs(h.line) < ON_LINE else f"broom {inches(h.line)} {'narrow' if h.line < 0 else 'wide'}")
    if h.dweight is not None and h.family is not None and abs(h.dweight) > 0.5:
        bits.append(f"{abs(h.dweight):.0f} ft {'heavy' if h.dweight > 0 else 'light'}")
    if h.blocked:
        bits.append("path blocked")
    if h.illegal:
        bits.append("rule would undo it")
    return ", ".join(bits)


def _rows_html(ds: list[Decision]) -> str:
    trs = ""
    for d in ds:
        sit = f"{'+' if d.diff > 0 else ''}{d.diff}{' H' if d.hammer else ''}"
        if d.first is None:
            own = '<span class="mut">went to the coach first</span>'
            better = ""
        else:
            g = d.g
            grade = chip(g.name, f" −{pc(g.loss, 1 if g.loss < 0.1 else 0)}" if g.costly else "") if g else '<span class="tag">not graded</span>'
            note = _hand_line(d.first)
            own = (f"{e(d.first.name)} <span class=\"mut\">· {e(wlabel(d.first.weight))}, {'in' if d.first.cw else 'out'}-turn</span><br>{grade}"
                   + (f' <span class="mut small">{e(note)}</span>' if note else ""))
            better = (f"{e(g.best['name'])}" + (f' <span class="mut small">makes {pc(g.best["make"])} vs {pc(g.mine_make)}</span>'
                                               if g.best["make"] >= 0 and g.mine_make >= 0 else "")) if g and g.costly else ""
        thrown = SRC_TAG[d.source]
        if d.source != "native":
            thrown += f"<br>{e(d.card)}"
        else:
            thrown += f' <span class="mut small">{CHANGE_WORDS[d.change]}</span>'
            note = _hand_line(d.thrown)
            if d.change in ("switched", "unseen"):
                thrown += f"<br>{e(d.thrown.name)}" + (f' <span class="mut small">{e(note)}</span>' if note else "")
            elif d.change == "tuned":
                moved = []
                if d.first.weight != d.thrown.weight:
                    moved.append(f"{wlabel(d.first.weight)} → {wlabel(d.thrown.weight)}")
                if d.first.cw != d.thrown.cw:
                    moved.append("other turn")
                if abs(d.first.broom - d.thrown.broom) >= SAME_BROOM:
                    moved.append(f"broom moved {inches(d.first.broom - d.thrown.broom)}")
                if d.thrown.name != d.first.name:
                    moved.insert(0, d.thrown.name)
                thrown += f'<br><span class="mut small">{e(", ".join(moved))}{" → " + e(note) if note else ""}</span>'
            if d.change != "first":
                thrown += ("<br>" + chip(d.thrown.grade.name, f" −{pc(d.thrown_loss, 1)}" if d.thrown.grade.costly else "")
                           if d.thrown.grade is not None else ' <span class="tag">not graded</span>')
        undo = f"retaken ×{d.retakes}" + (", new call" if d.retake_changed else "") if d.retakes else ""
        trs += (f"<tr><td>{d.end + 1}</td><td>{d.shot + 1}</td><td>{sit}</td><td>{own}</td><td>{better}</td>"
                f"<td>{thrown}</td><td class=\"mut small\">{undo}</td></tr>")
    return ('<table><tr><th>End</th><th>Stone</th><th>Score</th><th>Your own call (first set)</th><th>Coach\'s better call</th>'
            '<th>What you threw</th><th>Undo</th></tr>' + trs + "</table>")


def render(g: Game, ds: list[Decision], recent: list[tuple] | None = None) -> str:
    t = tally(ds)
    me = g.me
    tot = g.totals or [0, 0]
    result = ("In progress" if not g.over else "You won" if tot[me] > tot[1 - me] else "You lost" if tot[me] < tot[1 - me] else "Tied")
    title = f"{result} {tot[me]}–{tot[1 - me]}" if g.totals else result
    src, chg = t["source"], t["change"]
    first_avg = t["first_loss"] / t["graded"] if t["graded"] else 0.0
    thrown_avg = t["thrown_loss"] / t["thrown_known"] if t["thrown_known"] else 0.0
    chips = " ".join(chip(n, f": {t['first_grades'][n]}") for n in GRADE_NAMES if t["first_grades"][n])
    tiles = [
        (t["n"], "stones of yours that counted"),
        (src["native"], f"thrown on your own call ({chg['first']} as first set, {chg['tuned']} broom or weight moved, "
                        f"{chg['switched'] + chg['unseen']} a different shot)"),
        (src["card"] + src["card+"], "thrown from an AI card" + (f" ({src['card+']} changed after loading)" if src["card+"] else "")),
        (pc(first_avg, 1), f"win chance your own first call gave up, per stone ({t['graded']} graded)"),
        (pc(thrown_avg, 1), "per stone for what you threw, after the coach and the cards"),
        (g.undo_presses, f"Undo presses ({g.extra_throws} of your stones thrown again)"),
    ]
    tiles_html = "".join(f'<div class="tile"><b>{e(v)}</b><span class="mut small">{e(l)}</span></div>' for v, l in tiles)
    coach_use = (f"You pressed L {t['n_l']} times and asked for the hint {t['hints']} times. "
                 + (f"On {t['asked_first']} stones you went to the coach before setting a call of your own, and "
                    if t["asked_first"] else "")
                 + f"{t['no_l']} of your own calls were thrown without a grade. "
                 + (f"Where both were graded, moving your call after the coach's read (or taking its card) won back "
                    f"{pts(max(0.0, t['saved']))} of win chance, added up over {t['n_both']} stones." if t["n_both"] else ""))
    mix = (f"<b>Your own first calls:</b> {e(_mix_line(t['mix']))}.<br><b>The coach's picks on the same stones:</b> "
           f"{e(_mix_line(t['coach_mix']))}." if t["mix"] else "")
    sk = g.skills[me] if g.skills else None
    skill = (f" · your team's skill: line {sk[1]}, weight {sk[2]}, sweeping {sk[3]} (0 = perfect, 8 = worst)" if sk else "")
    when = "".join(f"<tr><td>{e(r['label'])}</td><td>{r['n']}</td><td>{len(r['costly'])}</td><td>{pts(r['loss'])}</td>"
                   f"<td>{pc(r['loss'] / r['n'], 1)}</td></tr>" for r in when_stats(ds))
    pairs = "".join(f"<tr><td>{e(WORD[a][0])}</td><td>{e(WORD[b][0])}</td><td>{len(items)}</td>"
                    f"<td>{pts(sum(d.g.loss for d in items))}</td><td class=\"mut small\">{e(_example(max(items, key=lambda d: d.g.loss)))}</td></tr>"
                    for (a, b), items in choice_pairs(ds))
    miss = "".join(f"<li><b>Miss side</b> on {e(WORD[grp][1])}: <b>{e(side)}</b> was better on {len(items)} of your own calls, "
                   f"+{pc(_mean(x for _, x in items), 1)} win chance each.</li>"
                   for (grp, side), items in sorted(miss_sides(ds), key=lambda kv: -len(kv[1]))[:4])
    recent_html = ""
    if recent and len(recent) > 1:
        all_ds = [replace(d, dated=True) for _, dd in recent for d in dd]
        names = ", ".join(gg.date for gg, _ in recent)
        tt = tally(all_ds)
        recent_html = (f'<div class="card"><h2>Habits across your last {len(recent)} games</h2>'
                       f'<div class="mut small" style="margin-bottom:10px">{e(names)} · {tt["n"]} stones, {tt["graded"]} own calls graded, '
                       f'{pc(tt["first_loss"] / tt["graded"] if tt["graded"] else 0, 1)} given up per own call</div>'
                       + rules_html(rules(all_ds), "Nothing repeats across these games yet.") + "</div>")
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Game summary</title><style>{CSS}</style></head><body><main>
<h1>Game summary: {e(title)}</h1>
<div class="mut">{e(g.date)} · {e(g.path.name)}{e(skill)}</div>
<div class="card">{_score_table(g)}</div>
<div class="card"><h2>Rules for your next game</h2>
{rules_html(rules(ds), "No pattern repeated in your own calls this game: nothing to change.")}
<div class="mut small" style="margin-top:10px">From your own first calls only (the call you set before the coach showed an answer). A rule needs
the same pattern at least twice, or one call that cost 7% or more.</div></div>
{recent_html}
<div class="card"><h2>Your calls and the AI's</h2><div class="tiles">{tiles_html}</div>
<p>{chips}</p><p>{mix}</p><p class="mut">{e(coach_use)}</p></div>
<div class="card"><h2>Type of shot: yours against the coach's</h2>
{('<table><tr><th>You called a</th><th>Coach had a</th><th>Times</th><th>Win chance given up</th><th>Costliest</th></tr>' + pairs + '</table>') if pairs else '<div class="mut">The coach had nothing better than your own first calls.</div>'}
</div>
<div class="card"><h2>Where in the end</h2>
<table><tr><th>Your own first calls</th><th>Graded</th><th>Coach had better</th><th>Win chance given up</th><th>Per call</th></tr>{when}</table></div>
<div class="card"><h2>Line: your broom</h2>{_line_html(ds)}</div>
<div class="card"><h2>Weight</h2>{_weight_html(ds)}{('<ul>' + miss + '</ul>') if miss else ''}</div>
<div class="card"><h2>Undo</h2>{_undo_html(g, ds)}</div>
<div class="card"><h2>Stone by stone</h2>{_rows_html(ds)}
<div class="mut small" style="margin-top:8px">Score = your lead before the end, H = you had the hammer. Grades are the ones the coach gave when
you pressed L (win chance below its best call, at your team's skill).</div></div>
</main></body></html>"""


def text(g: Game, ds: list[Decision]) -> str:
    """The same summary in a few lines, for the terminal."""
    t = tally(ds)
    tot = g.totals or [0, 0]
    src = t["source"]
    lines = [f"{g.path.name}: {tot[g.me]}–{tot[1 - g.me]} · {t['n']} stones: {src['native']} your own call, "
             f"{src['card'] + src['card+']} from an AI card · Undo ×{g.undo_presses} ({g.extra_throws} of your stones thrown again)"]
    if t["graded"]:
        lines.append(f"Own first calls: {pc(t['first_loss'] / t['graded'], 1)} win chance given up per stone "
                     "(" + ", ".join(f"{n} {t['first_grades'][n]}" for n in GRADE_NAMES if t["first_grades"][n]) + ")")
    for k, r in enumerate(rules(ds), 1):
        lines.append(f"{k}. {r.title}: {r.body}")
    return "\n".join(lines)


# ---------------------------------------------------------------- command line

def game_logs() -> list[Path]:
    return sorted(GAMES.glob("game_*.jsonl"))


def latest_games(n: int, upto: Game | None = None) -> list[Game]:
    """Your last n games with enough of your stones to count, oldest first (none later than `upto`)."""
    out = []
    for p in reversed(game_logs() if n > 0 else []):
        if upto is not None and p.name > upto.path.name:
            continue
        if p.stat().st_size < 50_000:
            continue
        for g in reversed(scan_all(p)):
            if upto is not None and p == upto.path and g.index > upto.index:
                continue
            if len(g.kept) >= MIN_STONES and not g.drill and len(out) < n:
                out.append(g)
        if len(out) >= n:
            break
    return out[::-1]


def _decide(path: Path, index: int) -> tuple:
    g = scan(path, index)
    return g, decisions(g)


def summarise(path: Path, games: int = 5, out: Path | None = None, index: int | None = None) -> tuple[Path, str]:
    """Write the summary page of one game of a log (default: the last one you played in it), with
    the habits across your last `games` games up to it. Returns (page, the short text)."""
    path = path.resolve()
    g = scan(path, index)
    others = [r for r in latest_games(games, upto=g) if (r.path, r.index) != (path, g.index)]
    pool = None
    if others:                  # the earlier games are read in their own processes while this one is read here
        from concurrent.futures import ProcessPoolExecutor
        try:
            pool = ProcessPoolExecutor(max_workers=min(4, len(others)))
            futs = [pool.submit(_decide, r.path, r.index) for r in others]
        except Exception:
            pool = None
    ds = decisions(g)
    try:
        recent = [f.result() for f in futs] if pool is not None else [(r, decisions(r)) for r in others]
    except Exception:           # a worker failed to start: read them here instead
        recent = [(r, decisions(r)) for r in others]
    finally:
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
    recent = sorted(recent + [(g, ds)], key=lambda r: (r[0].path.name, r[0].index)) if len(g.kept) >= MIN_STONES else recent
    out = out or g.page
    out.write_text(render(g, ds, recent), encoding="utf-8")
    return out, text(g, ds)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", type=Path, nargs="?", help="a game log (default: your latest game)")
    ap.add_argument("--games", type=int, default=5, help="how many recent games the 'habits' rules look across")
    ap.add_argument("--open", action="store_true", help="open the page in your browser")
    args = ap.parse_args(argv)
    path = args.log
    if path is None:
        played = [(p, g) for p in reversed(game_logs()) for g in [scan(p)] if g.kept and not g.drill]
        # the latest game you really played; a game given up after a few stones only if there is no other
        last = next((p for p, g in played if len(g.kept) >= MIN_STONES // 2), played[0][0] if played else None)
        if last is None:
            print("No game with your stones in data/games yet: play one with Play vs AI.command first.")
            return 1
        path = last
    out, summary = summarise(path, args.games)
    print(summary)
    print("wrote", out)
    if args.open:
        subprocess.run(["open", str(out)], check=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())

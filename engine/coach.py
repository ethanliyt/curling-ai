"""Coach panels for the in-game overlay, in plain curling language.

The engine sends structured panels (cards with win / make bars and an outcome bar) that the
bridge renders. Calls are described the way you set them in the game: handle, the weight's
exact dropdown label, and the broom in feet and inches left or right of the centre line.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from . import constants as C
from .search import NEAR_TIE_MAKE, Scored, Situation, lookahead_stones
from .valuenet import models_key
from .wp import KMAX, WinProb, win_table

KS = np.arange(-KMAX, KMAX + 1)

# The game's own weight dropdown labels (DropdownWeight options), so the coach names exactly
# what you see in the Shot Call dropdown.
GAME_WEIGHT_LABELS = [
    "0- (hogged)", "0 (hog line, ~21 sec)", "0+ (just over, ~19 sec)", "1 (long guard, ~18 sec)",
    "1+ (med-long guard)", "2 (medium guard, ~17 sec)", "2+ (med-close guard)", "3 (close guard, ~16 sec)",
    "3+ (almost biting, ~15.5 sec)", "Biting top 12' (15.35 sec)", "4 (top 12', 15.2 sec)", "4+ (15.1 sec)",
    "5 (top 8', 14.9 sec)", "5+ (14.8 sec)", "6 (top 4')", "7 (T-line, 14.5 sec)", "8 (back 4', 14.35 sec)",
    "8+ (14.2 sec)", "9 (back 8', 14.1 sec)", "9+ (14.0 sec)", "10 (back 12', 13.9 sec)", "Backline (13.8 sec)",
    "Backline+ (13.5 sec)", "Hack (13.25 sec)", "Hack+ (13 sec)", "Board (12.7 sec)", "Board+ (12.1 sec)",
    "Control- (11.5 s)", "Control (11 s)", "Control+ (10.5 s)", "Normal (10 s)", "Normal+ (9.5 sec)",
    "Peel (9 s)", "Peel (8.5 s)", "Peel (8 s)", "Peel (7.5 s)", "Peel (7 s)", "Peel (6.5 s)", "Peel (6 s)",
    "Peel (5.5 s)", "Peel (5 s)",
]
assert len(GAME_WEIGHT_LABELS) == 41

GREEN, LIGHT_GREEN, GREY, AMBER, RED = "#3fb950", "#9be9a8", "#8b949e", "#d29922", "#f85149"
UP, DOWN = "#7ee787", "#ffa198"         # a difference that is good / bad for the thrower

# Cards side by side: end odds that differ by less than this (whole points) are left unmarked, and
# win chances closer than LEVEL_TOL are called level. Sampling noise on a difference between two
# shown cards is about 1.4 points for the end odds and 0.2 points for win chance (128 shared throws,
# Beginner-Intermediate), and the value nets add their own error on top.
ODDS_SHOW_PTS = 3
LEVEL_TOL = 0.005


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def whole(x: float) -> int:
    """A probability as whole percentage points, rounded half up (as shown on the cards)."""
    return int(np.floor(100.0 * x + 0.5))


def signed(n: int) -> str:
    return f"+{n}" if n > 0 else f"−{-n}"


def p1(x: float) -> str:
    """Percent with one decimal near 0 or 100, where whole percents all look the same."""
    v = 100.0 * x
    if v >= 99.95:
        return "100%"
    if v < 0.05:
        return "0%"
    return f"{v:.1f}%" if (v >= 89.95 or v <= 10.05) else f"{v:.0f}%"


# ---------------------------------------------------------------- lopsided games

def win_mode(w_best: float) -> str:
    """How to show win chances on a panel, from the viewer's best option: whole percents in a
    close game; loss risk with a decimal above 90% (96.4% vs 95.1% is 3.6% vs 4.9% loss risk:
    one call loses a third more often); win chance with a decimal below 10%."""
    return "loss" if w_best >= 0.9 else "low" if w_best <= 0.1 else "normal"


def apply_win(c: dict, w: float, mode: str) -> None:
    """Put the viewer's win chance `w` on card `c`. In lopsided games the overlay's whole-percent
    Win box would read 96% on every card, so the number goes in the headline with a decimal."""
    if mode == "normal":
        c["win"] = round(w, 3)
        return
    c["win"] = -1.0
    # no "<" in overlay text: Unity rich text reads it as the start of a tag and drops the rest
    if mode == "loss":
        lr = 100.0 * (1.0 - w)
        txt = "loss risk under 0.1%" if lr < 0.05 else f"loss risk {lr:.1f}%"
        c["headline"] += f"   <color=#ffa198>{txt}</color>"
    else:
        wv = 100.0 * w
        txt = "win under 0.1%" if wv < 0.05 else f"win {wv:.1f}%"
        c["headline"] += f"   <color=#7ee787>{txt}</color>"


# ---------------------------------------------------------------- the end view

@dataclass
class EndGoal:
    """What this end needs, from the scoreboard: the end results (for one team) that keep or raise
    its game win chance compared with the start of the end."""
    good: np.ndarray        # bool over end results k = -8..8 for that team
    label: str              # e.g. "score 2+ or blank", "force them to 1 or steal"


def end_goal(sit: Situation, team: int, opp: str = "them", wpt: WinProb | None = None) -> EndGoal:
    wpt = wpt or win_table(models_key(), sit.skills, sit.ice)
    d = sit.score[team] - sit.score[1 - team]
    u = wpt.end_value_vector(team, sit.end, d, sit.hammer)
    w0 = wpt.team_wp(team, sit.end, d, sit.hammer)
    good = u >= w0 - 1e-6
    label = goal_label(good, team == sit.hammer, opp)
    if (w0 >= 0.995 or w0 <= 0.005) and not good.all():
        label += " (game all but decided)"
    return EndGoal(good, label)


def goal_label(good: np.ndarray, hammer: bool, opp: str = "them") -> str:
    """Name a set of good end results in skip's language. A team's game win chance rises with its
    end result except at a blank (which keeps the hammer where it is), so the set is 'k >= m',
    plus or minus the blank."""
    ks = [k for k in range(-KMAX, KMAX + 1) if good[k + KMAX]]
    if len(ks) == 2 * KMAX + 1:
        return "any result (the game is decided)"
    blank = 0 in ks
    nz = [k for k in ks if k != 0]
    if not nz:
        return "blank"
    m = min(nz)
    if hammer:
        if m >= 2:
            return f"score {m}+" + (" or blank" if blank else "")
        if m == 1:
            return "score or blank (no steal)" if blank else "score at least 1"
        return f"no steal of {1 - m}+"
    if m >= 1:
        return ("steal" if m == 1 else f"steal {m}+") + (" or blank" if blank else "")
    if m == -1:
        return f"hold {opp} to 1 or less" if blank else f"force {opp} to 1 or steal"
    return f"hold {opp} to {-m} or less"


def goal_share(s: Scored, goal: EndGoal) -> float:
    return float(s.dist[goal.good].sum())


def fine_goals(cards: list[Scored], goal: EndGoal) -> bool:
    """One decimal on every card of a panel when any end goal % is near 0 or 100."""
    return any(g >= 0.8995 or g <= 0.1005 for g in (goal_share(s, goal) for s in cards))


def end_line(s: Scored, goal: EndGoal, who: str = "", fine: bool | None = None,
             ref: Scored | None = None, ref_name: str = "#1") -> str:
    """End goal % and average points this end; with `ref`, the end goal's difference from that card
    when it is ODDS_SHOW_PTS or more."""
    g = goal_share(s, goal)
    gs = p1(g) if fine is None else (f"{100 * g:.1f}%" if fine else pct(g))
    e = float(s.dist @ KS)
    if goal.good.all():                 # decided game: every result is "good", only points tell
        return f"{who + ' a' if who else 'A'}verages {e:+.1f} pts this end."
    if ref is not None:
        dg = whole(g) - whole(goal_share(ref, goal))
        if abs(dg) >= ODDS_SHOW_PTS:
            gs += f" ({signed(dg)} vs {ref_name})"
    if who:
        return f"{who}'s end goal {gs} · {who} averages {e:+.1f} pts this end."
    return f"End goal {gs} · averages {e:+.1f} pts this end."


def tie_notes(top: list[Scored], mode: str = "normal") -> list[str]:
    """For cards 2+ (sorted by win chance): level with #1 when within the AI's margin, otherwise how
    far behind it is, to a decimal (the cards show whole percents). In lopsided games the headline
    already gives each card's loss risk or win chance to a decimal, so only near-exact ties are named."""
    out = [""] * len(top)
    if not top:
        return out
    tol = LEVEL_TOL if mode == "normal" else 0.002
    a = top[0]
    for j, b in enumerate(top[1:], start=1):
        gap = a.wp - b.wp
        if abs(gap) < tol:
            # an easier level call is named, not put first: picking it cost 2.3% a game (search.NEAR_TIE)
            easier = b.make >= a.make + NEAR_TIE_MAKE
            out[j] = (f"Level with #1 on win chance (within {100 * tol:.1f}%)" +
                      (f", and easier to make ({100 * b.make:.0f}% vs {100 * a.make:.0f}%)." if easier else "."))
        elif mode == "normal":
            out[j] = f"{100 * gap:.1f}% behind #1 on win chance."
    return out


def ft_in(x: float) -> str:
    a = abs(x)
    f = int(a)
    inch = (a - f) * 12.0
    if inch >= 11.95:
        f, inch = f + 1, 0.0
    return f"{f}' {inch:.1f}\""


def handle_words(cw: bool) -> str:
    return "clockwise (in-turn)" if cw else "counter-clockwise (out-turn)"


def broom_words(x: float) -> str:
    if abs(x) < 0.05:
        return "broom on the centre line"
    return f"broom {ft_in(x)} {'left' if x < 0 else 'right'}"


def weight_kind(w: int) -> str:
    if w <= 2:
        return "hog-line weight"
    if w <= 8:
        return "guard weight"
    if w <= 14:
        return "draw weight"
    if w == 15:
        return "T-line draw weight"
    if w <= 21:
        return "back-house draw weight"
    if w <= 26:
        return "soft-hit weight"
    if w <= 29:
        return "control takeout weight"
    if w <= 31:
        return "normal takeout weight"
    return "peel weight"


WEIGHT_MISS = {0: "light", 1: "", 2: "heavy"}


def miss_words(c) -> str:
    """Which way the call is set to miss (the game's weight / line tolerance dropdowns): "miss light",
    "miss heavy and wide"... Wide / narrow is relative to the curl: narrow = inside the broom (the stone
    over-curls), wide = outside it. Empty when both settings are neutral."""
    parts = []
    w = WEIGHT_MISS.get(int(c.weight_tol), "")
    if w:
        parts.append(w)
    lt = int(c.line_tol)
    if lt:
        tx = c.target[0] if c.target else None
        if tx is not None and abs(tx - c.broom_x) >= 0.25:
            parts.append("narrow" if (tx - c.broom_x) * lt > 0 else "wide")
        else:
            parts.append("left" if lt < 0 else "right")
    return "miss " + " and ".join(parts) if parts else ""


def miss_change(s: Scored, base: tuple | None = None, who: str = "the usual") -> str:
    """'Miss side: heavy instead of the usual light (+0.6% win chance).' when the search set a miss side
    other than the call's default (or `base`, e.g. yours) and it gains win chance; else empty."""
    base = base or s.default_tol
    if base is None or s.miss_gain < 0.0005:
        return ""
    now = miss_words(s.call)[5:] or "centre / neutral"
    was = miss_words(dataclasses.replace(s.call, line_tol=base[0], weight_tol=base[1]))[5:]
    gain = f"+{100 * s.miss_gain:.1f}% win chance"
    if was:
        return f"Miss side: <b>{now}</b> instead of {who} {was}: {gain}."
    return f"Miss side: <b>{now}</b>: {gain} over centre / neutral tolerances."


def call_detail(c) -> str:
    miss = miss_words(c)
    return (f"{handle_words(c.cw)} · {weight_kind(c.weight)}: “{GAME_WEIGHT_LABELS[c.weight]}” · {broom_words(c.broom_x)}"
            + (f" · {miss}" if miss else ""))


def headline(name: str) -> str:
    return name[:1].upper() + name[1:] if name else name


def outcome_segments(s: Scored, hammer_team: bool, ref: Scored | None = None) -> list[dict]:
    """How this end finishes after the call, from the thrower's side: the overlay shows one tile per
    result. With `ref` (the card it is compared with), each tile also carries the difference in whole
    points when it is ODDS_SHOW_PTS or more, coloured by whether more of that result is good (best
    result), bad (worst result) or depends on the score (the middle ones, grey)."""
    o = s.odds(hammer_team)
    if hammer_team:
        spec = [("Score 2+", "score 2+", GREEN, 1), ("Take 1", "take 1", LIGHT_GREEN, 0),
                ("Blank", "blank", GREY, 0), ("Stolen", "stolen", RED, -1)]
    else:
        spec = [("Steal", "steal", GREEN, 1), ("Force to 1", "force 1", LIGHT_GREEN, 0),
                ("Blank", "blank", GREY, 0), ("Give up 2+", "give up 2+", RED, -1)]
    ro = ref.odds(hammer_team) if ref is not None else None
    out = []
    for lab, key, col, sign in spec:
        p = float(o.get(key, 0.0))
        seg = {"label": lab, "p": round(p, 3), "pct": whole(p), "color": col}
        if ro is not None:
            d = whole(p) - whole(float(ro.get(key, 0.0)))
            if abs(d) >= ODDS_SHOW_PTS:
                seg["d"] = d
                seg["dcolor"] = UP if sign * d > 0 else DOWN if sign * d < 0 else GREY
        out.append(seg)
    return out


def _good_bad(s: Scored, hammer_team: bool) -> tuple[float, float]:
    o = s.odds(hammer_team)
    return (o["score 2+"], o["stolen"]) if hammer_team else (o["steal"], o["give up 2+"])


def reasons(cards: list[Scored], hammer_team: bool) -> list[str]:
    """One short reason per card, comparing it with the other shown options."""
    if not cards:
        return []
    out = []
    goods = [_good_bad(s, hammer_team)[0] for s in cards]
    bads = [_good_bad(s, hammer_team)[1] for s in cards]
    blanks = [s.odds(hammer_team)["blank"] for s in cards]
    for i, s in enumerate(cards):
        r = []
        if len(cards) > 1 and s.make == max(c.make for c in cards) and s.make > min(c.make for c in cards) + 0.04:
            r.append("easiest to make")
        if len(cards) > 1 and bads[i] == min(bads) and bads[i] < max(bads) - 0.04:
            r.append("lowest steal risk" if hammer_team else "lowest risk of giving up 2+")
        if len(cards) > 1 and goods[i] == max(goods) and goods[i] > min(goods) + 0.04:
            r.append("best chance to score 2+" if hammer_team else "best chance to steal")
        if hammer_team and len(cards) > 1 and blanks[i] == max(blanks) and blanks[i] > 0.15:
            r.append("best chance to blank and keep the hammer")
        out.append(headline(", ".join(r[:2])) + "." if r else "")
    return out


HIT_KINDS = ("hit", "peel", "tap", "raise", "double", "triple", "runback", "split", "tick")


def risk_line(s: Scored) -> str:
    """Obstacles (stones in front of the target) vs backing (level with / behind it), from the
    simulated throws. Backing isn't a risk: a heavy draw that stops on it is often the plan."""
    parts = []
    hit = s.call.kind in HIT_KINDS
    if s.clip >= 0.05:
        parts.append(f"Misses and hits a stone in front on {pct(s.clip)} of throws." if hit else
                     f"Runs into a stone on the way on {pct(s.clip)} of throws.")
    if s.backing >= 0.05:
        parts.append(f"Misses and hits a stone behind on {pct(s.backing)} of throws." if hit else
                     f"Comes to rest on the backing (touches a stone at or behind the target) on {pct(s.backing)} of throws.")
    return " ".join(parts)


def card(s: Scored, hammer_team: bool, rank: int = 0, why: str = "", tag: str = "",
         goal: EndGoal | None = None, win: float | None = None, mode: str = "normal", who: str = "",
         fine: bool | None = None, apply: bool = False, ref: Scored | None = None,
         ref_name: str = "#1") -> dict:
    """One call as a card. `win` is the viewer's win chance (default: the thrower's), `goal` adds
    the end goal % and average points this end, `who` names the thrower when it isn't you.
    `apply` attaches the call's controls so clicking the card loads it into the game. `ref` is the
    card this one is compared with (named `ref_name`): the end odds and end goal show differences."""
    c = s.call
    parts = [end_line(s, goal, who, fine, ref, ref_name) if goal is not None else "", why, miss_change(s),
             risk_line(s)]
    out = {"rank": rank, "headline": headline(c.name) if c.name != "your call" else "Your call",
           "detail": call_detail(c), "make": round(s.make, 3),
           "outcomes": outcome_segments(s, hammer_team, ref), "why": " ".join(p for p in parts if p), "tag": tag}
    apply_win(out, s.wp if win is None else win, mode)
    # The overlay lays the headline out next to a flexible space, which squeezes it to its
    # shortest wrap width and clips the wrapped tail ("Medium centre guard" showed as "Medium
    # centre"). Non-breaking spaces make it one unbreakable word, so it gets its full width.
    # (Tags like <color=#..> contain no spaces, so they are untouched.)
    out["headline"] = out["headline"].replace(" ", "\u00a0")
    if apply:
        out["apply"] = c.to_play()
        out["name"] = headline(c.name)
    return out


def situation(sit: Situation, team: int) -> str:
    me, them = sit.score[team], sit.score[1 - team]
    score = "tied" if me == them else (f"you lead {me}–{them}" if me > them else f"you trail {me}–{them}")
    ham = "you have the hammer" if sit.hammer == team else "they have the hammer"
    end = sit.end + 1
    end_txt = f"End {end} of 8" if end <= 8 else "Extra end"
    return f"{end_txt} · stone {sit.shot + 1} of 16 · {ham} · {score}"


def distinct(ranked: list[Scored], n: int = 3) -> list[Scored]:
    """Best n calls with different names (variants of one call differ only in broom/handle)."""
    out, seen = [], set()
    for s in ranked:
        if s.call.name in seen:
            continue
        seen.add(s.call.name)
        out.append(s)
        if len(out) == n:
            break
    return out


OFFENCE = ("draw", "guard", "freeze", "come-around", "tap", "raise", "split")
DEFENCE = ("hit", "peel", "double", "triple", "runback", "tick", "throwaway")


def game_plan(sit: Situation, ranked: list[Scored], goal: EndGoal | None = None) -> str:
    """Offence (put stones in play) or defence (take them out)? From the AI's own numbers: the
    best draw-type call against the best hit, plus the main reason in this situation. `goal` (this
    end's goal for the thrower) keeps the reason in step with it: "score 2+" only when a single
    isn't good enough, "force" only when holding them to one is a good result."""
    off = [s for s in ranked if s.call.kind in OFFENCE]
    de = [s for s in ranked if s.call.kind in DEFENCE]
    if not off and not de:
        return ""
    if off and de:
        a, b = max(off, key=lambda s: s.wp), max(de, key=lambda s: s.wp)
        gap = a.wp - b.wp
        if abs(gap) < 0.003:
            return "Game plan: <b>either</b>: the best draw and the best hit are level on win chance."
        plan = "offence" if gap > 0 else "defence"
        how = f"best draw-type call {pct(a.wp)} vs best hit {pct(b.wp)}" if gap > 0 else \
              f"best hit {pct(b.wp)} vs best draw-type call {pct(a.wp)}"
        if max(a.wp, b.wp) >= 0.9 or max(a.wp, b.wp) <= 0.1:
            how = f"{'draw' if gap > 0 else 'hit'} better by {100 * abs(gap):.1f}%"
    else:
        plan = "offence" if off else "defence"
        how = "no " + ("hit" if off else "draw") + " makes the shortlist"
    team = sit.team
    me, them = sit.skills[team], sit.skills[1 - team]
    acc = (me.line + me.weight) - (them.line + them.weight)      # lower index = more accurate
    lead = sit.score[team] - sit.score[1 - team]
    ends_left = max(1, 8 - sit.end)
    why = []
    if plan == "offence":
        if acc <= -2:
            why.append("you're the more accurate team, so more stones in play favours you")
        if lead < 0:
            why.append("you're behind and need stones in play to score")
        if sit.hammer == team and not why:
            two = goal is None or not goal.good[1 + KMAX]
            why.append("with the hammer, stones in play are what let you score" + (" 2+" if two else ""))
        if sit.hammer != team and not why:
            force = goal is None or goal.good[-1 + KMAX]
            why.append("without the hammer, stones in play are what let you steal" + (" or force" if force else ""))
    else:
        if acc >= 2:
            why.append("they're the more accurate team, so keeping it clean favours you")
        if lead > 0:
            why.append("you're ahead" + (" late" if ends_left <= 3 else "") + ": fewer stones, fewer surprises")
        if not why:
            why.append("removing their stones does more for you here than adding yours")
    color = "#79c0ff" if plan == "offence" else "#d2a8ff"
    return (f"Game plan: <b><color={color}>{plan}</color></b> ({how}): " + "; ".join(why[:2]) + ".")


WIN_KEY = {
    "normal": "Win = YOUR chance to win the game after this call",
    "loss": "Loss risk = YOUR chance to LOSE the game after this call (shown when you're above 90%)",
    "low": "win = YOUR chance to win the game after this call, to a decimal (shown when you're below 10%)",
}
END_KEY = "End goal = chance the end finishes the way you want (named at the top)"
REPLY_KEY = f"<i>{lookahead_stones().capitalize()}: these numbers allow for the other team's best reply to each call</i>"
ODDS_KEY = (f"Tiles = how this end finishes after the call; ± = vs #1 when {ODDS_SHOW_PTS}+ points apart "
            f"(green = better for you, red = worse)")


def hint_panel(sit: Situation, ranked: list[Scored]) -> dict:
    team = sit.team
    hammer_team = team == sit.hammer
    # best first (a level call that is easier to make says so on its card)
    top = sorted(distinct(ranked, 3), key=lambda s: -s.wp)
    why = reasons(top, hammer_team)
    goal = end_goal(sit, team)
    mode = win_mode(max(s.wp for s in top)) if top else "normal"
    ties = tie_notes(top, mode)
    fine = fine_goals(top, goal)
    cards = [card(s, hammer_team, i + 1, " ".join(x for x in (why[i], ties[i]) if x),
                  "best" if i == 0 else "", goal, mode=mode, fine=fine, apply=True,
                  ref=top[0] if i > 0 else None) for i, s in enumerate(top)]
    plan = game_plan(sit, ranked, goal)
    return {"title": "Best calls for this shot",
            "subtitle": situation(sit, team) + f"\nThis end you want: <b>{goal.label}</b>"
                        + (f"\n{plan}" if plan else "")
                        + "\n<color=#79c0ff>Click a card to load that call into your Shot Call controls.</color>",
            "cards": cards,
            "lines": [f"<i>{WIN_KEY[mode]} · Makes = success rate at your skill setting</i>",
                      f"<i>{ODDS_KEY} · {END_KEY}</i>"] + ([REPLY_KEY] if any(s.depth == 2 for s in top) else [])}


def severity(best_wp: float, mine_wp: float) -> float:
    """Win chance lost, scaled up in lopsided games: loss / sqrt(4p(1-p)) at the best call's p.
    That is the plain loss in a close game (x1.0 at 50%, x1.25 at 80%) and halfway (geometrically)
    to relative risk near the ends (x2.6 at 96%, x5 at 99%), so going from 3.6% to 4.9% loss risk
    still counts as a real error instead of '1% below the best'."""
    p = min(0.99, max(0.01, best_wp))
    return max(0.0, best_wp - mine_wp) / (4.0 * p * (1.0 - p)) ** 0.5


GRADES = [(0.01, "Excellent call", GREEN), (0.03, "Good call", LIGHT_GREEN), (0.07, "Inaccuracy", AMBER),
          (0.15, "Mistake", "#f0883e"), (float("inf"), "Blunder", RED)]


def grade(best_wp: float, mine_wp: float) -> tuple[str, str]:
    """(name, colour) of a call's grade against the best one: the first GRADES step its severity
    fits. The one grading rule: the L panel, drill records, the post-game review (engine.review)
    and the drill builder (engine.drills) all use it."""
    sev = severity(best_wp, mine_wp)
    return next((n, c) for t, n, c in GRADES if sev <= t)


def verdict(best_wp: float, mine_wp: float, mode: str = "normal") -> tuple[str, str]:
    """Grade a call against the best one. Close games say the win chance it costs; lopsided ones
    compare loss risk (or win chance) to a decimal."""
    loss = max(0.0, best_wp - mine_wp)
    name, color = grade(best_wp, mine_wp)
    if loss < 0.0005:
        return "Excellent call: as good as the best option", GREEN
    if mode == "loss":
        return f"{name}: loss risk {100 * (1 - mine_wp):.1f}% vs {100 * (1 - best_wp):.1f}% for the best", color
    if mode == "low":
        return f"{name}: win chance {100 * mine_wp:.1f}% vs {100 * best_wp:.1f}% for the best", color
    if name == "Excellent call":
        return "Excellent call: as good as the best option", color
    if name == "Good call":
        return f"Good call: {pct(loss)} win chance below the best", color
    return f"{name}: costs {pct(loss)} win chance", color


def compare_sentence(mine: Scored, best: Scored, hammer_team: bool) -> str:
    parts = []
    if best.make - mine.make >= 0.05:
        parts.append(f"is easier to make ({pct(best.make)} vs {pct(mine.make)})")
    mg, mb = _good_bad(mine, hammer_team)
    bg, bb = _good_bad(best, hammer_team)
    if mb - bb >= 0.05:
        parts.append(("cuts the steal risk" if hammer_team else "cuts the risk of giving up 2+")
                     + f" ({pct(bb)} vs {pct(mb)})")
    if bg - mg >= 0.05:
        parts.append(("gives more chances to score 2+" if hammer_team else "gives more chances to steal")
                     + f" ({pct(bg)} vs {pct(mg)})")
    return ("The better call " + ", ".join(parts) + ".") if parts else ""


def quiz_panel(sit: Situation, mine: Scored, ranked_others: list[Scored], read: list[str] | None = None,
               better_miss: Scored | None = None) -> dict:
    """Grade your call against the best one. `read` = lines from callread (what call your
    settings are going for, and how your broom and weight compare with it). `better_miss` = your
    call with a better miss side (Searcher.better_miss_side), named under the grade."""
    team = sit.team
    hammer_team = team == sit.hammer
    best = ranked_others[0]
    mode = win_mode(max(best.wp, mine.wp))
    goal = end_goal(sit, team)
    text, color = verdict(best.wp, mine.wp, mode)
    fine = fine_goals([mine, best], goal)
    cards = [card(mine, hammer_team, 0, "", "yours", goal, mode=mode, fine=fine)]
    # The read of your call (broom / weight check) and warnings go right under the grade, above
    # the cards, so a tall panel can't push them off screen; the "not what you meant?" tip goes last.
    note = [l for l in (read or []) if not l.startswith("<i>Not what you meant")]
    lines = [l for l in (read or []) if l.startswith("<i>Not what you meant")]
    blocker = mine.call.meta.get("blocked_by") if mine.call.meta else None
    if blocker is not None and not read:
        from .shots import stone_label
        note.append(f"<color=#f0883e><b>Heads up:</b></color> even a perfect throw of your call runs into "
                    f"{stone_label(blocker)} on the way: the path is blocked.")
    if better_miss is not None:
        now = miss_words(mine.call)[5:] or "centre / neutral"
        note.append(f"<color=#d29922><b>Miss side:</b></color> <b>{miss_words(better_miss.call)[5:] or 'centre / neutral'}</b> "
                    f"would add +{100 * better_miss.miss_gain:.1f}% win chance with the same call (yours: {now}; "
                    f"the Tol. buttons under Shot Call).")
    if severity(best.wp, mine.wp) > 0.01:
        cards.append(card(best, hammer_team, 0, compare_sentence(mine, best, hammer_team), "better",
                          goal, mode=mode, fine=fine, apply=True, ref=mine, ref_name="yours"))
        note.append("<color=#79c0ff>Click the better call below to load it into your Shot Call controls.</color>")
        lines.insert(0, f"<i>Tiles = how this end finishes after the call; ± on the better call = vs yours when "
                        f"{ODDS_SHOW_PTS}+ points apart (green = better for you, red = worse)</i>")
    return {"title": "Your call, graded",
            "subtitle": situation(sit, team) + f"\nThis end you want: <b>{goal.label}</b>",
            "verdict": text, "verdict_color": color, "note": "\n".join(note), "cards": cards, "lines": lines,
            "data": quiz_data(mine, best)}


def quiz_data(mine: Scored, best: Scored) -> dict:
    """The grade's exact numbers, for the game log. The overlay ignores this key; engine.summary
    reads it instead of the rounded numbers on the cards."""
    top = best if best.wp > mine.wp else mine
    return {"wp": round(float(mine.wp), 4), "best_wp": round(float(top.wp), 4), "kind": mine.call.kind,
            "best_kind": best.call.kind, "best_name": best.call.name}


def ai_panel(sit: Situation, best: Scored, second: Scored | None) -> dict:
    """The AI's call. The win chance is shown from YOUR side (100% minus the AI's); the end goal,
    points and outcome bar are the AI's."""
    team = sit.team
    hammer_team = team == sit.hammer
    why = ""
    if second is not None:
        r = reasons([best, second], hammer_team)[0]
        gap = max(0.0, best.wp - second.wp)
        if not r and gap < 0.0005:
            more = float(best.dist @ KS) > float(second.dist @ KS) + 0.05
            r = (f"Level on win chance with its next option ({second.call.name})"
                 + (", and averages more points this end." if more else "."))
        elif not r:
            r = f"Edges its next option ({second.call.name}) by {p1(gap)}."
        why = r
    if best.tie_note:
        why = best.tie_note
    if why:
        why = "AI's aim: " + why[:1].lower() + why[1:]
    goal = end_goal(sit, team, opp="you")
    yours = 1.0 - best.wp
    mode = win_mode(yours)
    c = card(best, hammer_team, 0, why, "ai", goal, win=yours, mode=mode, who="AI")
    title = "AI's call  (loss risk shown is yours)" if mode == "loss" else "AI's call  (win % shown is yours)"
    return {"title": title, "subtitle": f"AI wants this end: <b>{goal.label}</b>", "cards": [c]}


def banner(s: Scored, hammer_team: bool) -> str:
    c = s.call
    miss = miss_words(c)
    return (f"AI calls: {headline(c.name)} ({handle_words(c.cw)}, {GAME_WEIGHT_LABELS[c.weight]}, {broom_words(c.broom_x)}"
            + (f", {miss}" if miss else "") + ")")


def feedback_panel(lines: list[str]) -> dict:
    return {"title": "How that throw went", "lines": lines}

"""The engine process: plays the AI team's shots in the game and answers coach requests.

  .venv/bin/python -m engine.server --ai-team blue          (you play yellow)
  .venv/bin/python -m engine.server --ai-team both --opponent heuristic --headless   (testing)

Connects to the in-game bridge (start the patched app first, or pass --launch/--headless).
"""
from __future__ import annotations

import argparse
import json
import queue
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

from . import coach
from . import constants as C
from .bridge_client import BridgeClient, BridgeClosed
from .game_process import ROOT, launch, running, stop
from .noise import Skill
from .physics import SWEEP_WEIGHT
from .rules import signed_score
from .search import Scored, Searcher, Situation, policy
from .shots import Call

TEAM_NAMES = {"yellow": 0, "blue": 1}
RETRY_THINK_S = 2.0       # the AI's second try after a failed search (seconds)
FALLBACK_WORDS = {"draw": "a plain draw", "hit": "a plain hit", "throwaway": "a throw-through"}
UI_KEYS = {"hint": "G", "lock_call": "L", "cloud": "X", "next_drill": "J", "retry_drill": "R"}


def sweep_model(sit: Situation) -> dict:
    """Friction constant and each team's sweep multiplier, so the bridge's sweep controller can
    dead-reckon its own effect between the sweepers' 3-second reads (as physics.simulate does)."""
    from .physics import P_K, P_SWEEP0, P_SWEEP1
    p = sit.params()
    return {"k": float(p[P_K]), "m": [float(p[P_SWEEP0]), float(p[P_SWEEP1])]}


def with_sweep_model(payload: dict, sit: Situation, team: int) -> dict:
    sw = payload.get("sweep")
    if isinstance(sw, dict) and sw.get("mode") == "weight":
        model = sweep_model(sit)
        sw["k"], sw["m"] = model["k"], model["m"][team]
    return payload


def controls_to_call(ctrl: dict) -> Call:
    """The call in the game's controls (or a delivered call). The broom is taken on the tee line
    (constants.tee_broom): the game throws along the line from the hack through the broom, so a
    broom clicked up or down the sheet is not thrown on its own x."""
    w = int(ctrl["weight"])
    return Call("your call", "your call", C.tee_broom(ctrl), w, ctrl["handle"] == "CW",
                int(ctrl.get("line_tol", 0)), int(ctrl.get("weight_tol", C.default_weight_tolerance(w))),
                SWEEP_WEIGHT if w <= C.DRAW_MAX_INDEX else 0, 93.0 - C.DF[w], (), -1)


def infer_intent(pt, sit: Situation, call: Call) -> Call:
    """Classify the user's call from a perfect throw (draw/guard/hit/tap...), so its make % means
    'did it do what a perfect throw of it would do'."""
    import dataclasses

    from .physics import Position, throw
    from .rules import delivered_index, is_guard
    shooter = delivered_index(sit.shot, sit.hammer)
    before = Position()
    before.pos[:] = sit.pos
    before.alive[:] = sit.alive
    before.alive[shooter] = False
    out, _, hit = throw(before, shooter, call.broom_x, C.DF[call.weight], call.cw, sit.params())
    if not hit[shooter]:
        if out.alive[shooter]:
            p = out.pos[shooter]
            kind = "guard" if is_guard(p[0], p[1]) else "draw"
            return dataclasses.replace(call, kind=kind, target=(float(p[0]), float(p[1])))
        return dataclasses.replace(call, kind="throwaway")
    j = pt.first_blocker(call.weight, call.cw, call.broom_x, sit.pos, before.alive)
    if j < 0:
        return call
    mine = j // 8 == sit.team
    # up to "Backline+" a tap or raise, "Hack" and up a hit: the limit the call reader names it by
    kind = ("raise" if mine else "tap") if call.weight <= C.TAP_MAX_INDEX else "hit"
    meta = dict(call.meta)
    if call.weight <= C.DRAW_MAX_INDEX:
        meta["blocked_by"] = j    # draw weight that runs into a stone: probably not what was meant
    # a shot the simulation scan names (double, runback, roll to cover, raise to a spot, split,
    # tick): 'made' then means what a perfect throw of it does
    from .combos import call_kind, outcome
    res = outcome(pt, sit.params(), sit.pos, sit.alive, sit.shot, sit.hammer, call.weight, call.cw,
                  call.broom_x)
    if res.kind:
        kind = call_kind(res)
        meta["stones"] = res.out
        meta["combo"] = res.kind
        meta.pop("blocked_by", None)
        if res.kind in ("raise", "roll to cover"):
            k = res.first if res.kind == "raise" else shooter
            if out.alive[k]:
                meta["spot"] = (float(out.pos[k, 0]), float(out.pos[k, 1]))
    return dataclasses.replace(call, kind=kind, target=(float(sit.pos[j, 0]), float(sit.pos[j, 1])),
                               target_stone=j, meta=meta)


def read_name(read: list[str], fallback: str) -> str:
    """The call's name from the call read's head line ("Read as: draw to the button (...)")."""
    head = next((l for l in read or [] if "Read as" in l or "Your target" in l), "")
    return head.split("</b>", 1)[-1].split(" (", 1)[0].strip() if head else fallback


class Engine:
    def __init__(self, client: BridgeClient, ai_teams: list[int], think_s: float, display_delay: float,
                 heuristic_teams: list[int], auto_next_end: bool, auto_sweep_teams: list[int] | None = None,
                 drills: bool = False, drill_set: str | None = None):
        self.client = client
        self.drills = drills                       # drill session (see engine.drills)
        self.drill_set = drill_set                 # None: every drill; "late": stones 13-16 only
        self.drill: dict | None = None             # the drill on the ice
        self.drill_queue: list[dict] = []
        self.drill_done = 0
        self.drill_skills = None                   # (your Skill, opponent Skill)
        self.ai_teams = ai_teams
        self.heuristic_teams = heuristic_teams
        self.think_s = think_s
        self.display_delay = display_delay
        self.auto_next_end = auto_next_end
        self.auto_sweep_teams = auto_sweep_teams or []
        self.searcher = Searcher()
        self.game_over = None
        self.pre_state: dict[tuple, dict] = {}     # (end, shot) -> state at the start of the shot
        self.intent: dict[tuple, tuple] = {}
        self.delivered: dict[tuple, dict] = {}
        self._sweep_model_sent: dict | None = None
        self.backlog: deque = deque()             # messages read ahead while the AI was thinking
        self.log_path: Path | None = None          # this game's log (set by main): the game summary reads it

    def configure(self):
        self.client.send("config", ai_teams=sorted(set(self.ai_teams) | set(self.heuristic_teams)),
                         display_delay=self.display_delay, auto_next_end=self.auto_next_end,
                         match_mode=True, enforce_no_tick=True, auto_sweep_teams=self.auto_sweep_teams,
                         drill_mode=self.drills)

    # ---------------------------------------------------------------- drills
    def situation(self, st: dict) -> Situation:
        """The game position; in a drill, with the drill's end, score and the two teams' skills."""
        import dataclasses
        sit = Situation.from_state(st)
        if self.drill is None or self.drill_skills is None:
            return sit
        from .drills import you
        mine, opp = self.drill_skills
        skills = (mine, opp) if you(self.drill) == 0 else (opp, mine)
        return dataclasses.replace(sit, end=int(self.drill["end"]), score=tuple(self.drill["score"]), skills=skills)

    def next_drill(self, retry: bool = False):
        from . import drills
        if not retry or self.drill is None:
            if not self.drill_queue:
                self.drill_queue = drills.order(drills.load_all(self.drill_set))
                if not self.drill_queue:
                    self.client.send("panel", slot="coach", title="No drills yet",
                                     lines=["Build them first: .venv/bin/python -m engine.drills late"])
                    return
            self.drill = self.drill_queue.pop(0)
            self.drill_done += 1
        self.client.send("drill_setup", stones=drills.delivery(self.drill))

    def drill_ready(self, st: dict):
        from . import drills
        d = self.drill
        if d is None:
            return
        key = (st["end"], st["shot"])
        if st.get("hammer") != 1 or st.get("shot") != d["shot"]:
            self.client.send("panel", slot="coach", title="Drill setup problem",
                             lines=[f"Expected shot {d['shot'] + 1} with Blue holding the hammer; the game has shot "
                                    f"{st.get('shot', -1) + 1}. Press J to try the next drill."],
                             buttons=[{"label": "Next drill (J)", "action": "next_drill"}])
            return
        self.pre_state[key] = st               # the same (end, shot) is reused by every drill
        self.intent.pop(key, None)
        self.delivered.pop(key, None)
        e = drills.load_stats().get(d["id"])
        lines = [d["note"]] if d.get("note") else []
        if e:
            last = e["history"][-1] if e["history"] else None
            lines.append(f"<i>Tried {e['attempts']}x before; best {100 * e['best_loss']:.1f}% below the engine's best"
                         + (f", last time: {last['grade']}" if last else "") + ".</i>")
        lines.append("Set your call (broom, weight, handle), then press <b>L</b> to lock it in. "
                     "<b>G</b> peeks at the hints. Throw it afterwards to practise the shot.")
        n_total = self.drill_done + len(self.drill_queue)
        colour = "Yellow" if drills.you(d) == 0 else "Blue"
        self.client.send("panel", slot="coach", title=f"Drill {self.drill_done} of {n_total}: {d['title']}",
                         subtitle=drills.situation_text(d) + f" · you throw {colour}",
                         lines=lines, buttons=[{"label": "Retry (R)", "action": "retry_drill"},
                                               {"label": "Next drill (J)", "action": "next_drill"}])

    # ---------------------------------------------------------------- bookkeeping
    def forget_from(self, end, shot):
        """A stone was taken back (Undo), or a drill was set up on its (end, shot): what was kept for
        that stone and for the later stones of the end (position, delivered call, right-click
        target) belongs to throws that no longer count."""
        if shot is None:
            return
        for kept in (self.pre_state, self.delivered, self.intent):
            for k in [k for k in kept if k[0] == end and k[1] is not None and k[1] >= shot]:
                del kept[k]

    def note_state(self, msg: dict):
        """Keep the position each stone is thrown in: the LATEST state seen for its (end, shot)
        before it is delivered, whatever the state's reason (rock in the hack, a no-tick restore,
        stones placed by hand, an Undo, a reconnect, a key press...). The first one used to win, so
        feedback used the position from before an Undo or a restore. A state taken while stones
        are moving, or after the stone was delivered, never replaces it; a retake (which can come
        after the end looked finished: the last stone taken back) starts the stone afresh.
        engine.review.load applies the same rule to a game log."""
        st = msg.get("state") or {}
        end, shot = st.get("end"), st.get("shot")
        if msg.get("type") == "state" and (msg.get("retake") or msg.get("reason") == "drill_ready"):
            self.forget_from(end, shot)
        if not isinstance(shot, int) or not 0 <= shot <= 15 or st.get("rocks_moving"):
            return
        if (end, shot) not in self.delivered:
            self.pre_state[(end, shot)] = st

    # ---------------------------------------------------------------- errors
    def report_error(self, where: str):
        """Log the exception being handled, with its traceback. The engine keeps running."""
        import traceback
        print(f"{where} failed (the engine keeps running):\n{traceback.format_exc()}", flush=True)

    def recover(self, e: BaseException):
        """A worker that died leaves the pool refusing every later search: start a fresh one."""
        from concurrent.futures import BrokenExecutor
        if isinstance(e, BrokenExecutor):
            try:
                self.searcher.restart_pool()
                print("  search workers restarted", flush=True)
            except Exception:
                self.report_error("restarting the search workers")

    def drill_buttons(self) -> dict:
        if self.drills and self.drill is not None:
            return {"buttons": [{"label": "Retry (R)", "action": "retry_drill"},
                                {"label": "Next drill (J)", "action": "next_drill"}]}
        return {}

    def coach_error(self, action):
        """Tell the player a hint / grade / cloud request failed (the bridge is showing its
        'Grading your call…' placeholder) and which key to press again."""
        key = UI_KEYS.get(action)
        again = f"Press <b>{key}</b> again." if key else "Press the key again."
        self.client.send("panel", slot="coach", title="The coach hit an error",
                         lines=[f"Nothing was graded or recorded. {again}",
                                "<i>The game carries on. The details are in the engine's window.</i>"],
                         **self.drill_buttons())

    # ---------------------------------------------------------------- handlers
    def on_turn(self, msg: dict):
        """The AI's shot. It must always be thrown: a search that fails is tried once more with a
        small budget (on fresh workers if one died), and if that fails too a plain call from the
        rollout policy is thrown instead, with a banner that says it is a fallback."""
        for attempt, think in enumerate((self.think_s, min(self.think_s, RETRY_THINK_S))):
            try:
                self.ai_turn(msg, think)
                return
            except BridgeClosed:
                raise
            except Exception as e:
                self.report_error(f"AI turn (try {attempt + 1} of 2)")
                self.recover(e)
        self.fallback_turn(msg)

    def ai_turn(self, msg: dict, think_s: float):
        st = msg["state"]
        sit = Situation.from_state(st)
        team = sit.team
        t0 = time.time()
        if team in self.heuristic_teams:
            pt = self.searcher.path_table(sit)
            call = policy(pt, sit.pos, sit.alive, sit.shot, sit.hammer)
            payload = with_sweep_model(call.to_play(), sit, team)
            self.client.send("play", turn_id=msg["turn_id"], delay=self.display_delay,
                             banner="Heuristic opponent", **payload)
            return
        self.client.send("status", text="AI is thinking…")
        ranked = self.searcher.choose(sit, budget_s=think_s, top=12)
        if self.turn_is_stale(st):
            print(f"  [{time.time() - t0:4.1f}s] end {sit.end + 1} shot {sit.shot + 1}: the position changed "
                  f"while the AI was thinking (a stone was taken back); waiting for the new turn", flush=True)
            return
        best = ranked[0]
        hammer_team = team == sit.hammer
        payload = with_sweep_model(best.call.to_play(), sit, team)
        try:
            # the next option with a different name (not the same call with another broom or handle)
            second = next((s for s in ranked[1:] if s.call.name != best.call.name), None)
            panel = coach.ai_panel(sit, best, second)
            banner = coach.banner(best, hammer_team)
        except Exception:               # the explanation is a nice-to-have: the call is still thrown
            self.report_error("the AI's panel")
            panel, banner = None, f"AI calls: {best.call.name}"
        if panel is not None:
            self.client.send("panel", slot="ai", **panel)
        self.client.send("play", turn_id=msg["turn_id"], delay=self.display_delay, banner=banner, **payload)
        try:
            miss = coach.miss_words(best.call)
            print(f"  [{time.time() - t0:4.1f}s] end {sit.end + 1} shot {sit.shot + 1} "
                  f"{'YB'[team]}: {best.call.name}{f' ({miss})' if miss else ''} "
                  f"(AI win chance {best.wp:.0%}, makes {best.make:.0%})", flush=True)
        except Exception:               # the call is on its way: a logging slip must not repeat it
            pass

    def fallback_call(self, st: dict) -> tuple[Call, Situation | None]:
        """A plain call that needs no search: what the rollout policy would throw (a hit on their
        shot stone, a draw, a guard). If even that fails, an out-turn T-line draw with the curl's
        width of ice."""
        try:
            sit = Situation.from_state(st)
            return policy(self.searcher.path_table(sit), sit.pos, sit.alive, sit.shot, sit.hammer), sit
        except Exception:
            self.report_error("the fallback call")
        try:
            curl = C.ice_curl_ft(int(st["ice"][0]))
        except Exception:
            curl = 4.5
        return Call("draw", "", -curl, 15, False, 0, 0), None

    def fallback_turn(self, msg: dict):
        """The search failed twice: throw a plain call so the game goes on, and say so."""
        st = msg.get("state") or {}
        try:
            if self.turn_is_stale(st):
                return
        except Exception:
            pass
        call, sit = self.fallback_call(st)
        payload = call.to_play()
        try:
            if sit is not None:
                payload = with_sweep_model(payload, sit, sit.team)
            elif payload["sweep"].get("mode") == "weight":
                payload["sweep"] = {"mode": "none"}
        except Exception:
            payload["sweep"] = {"mode": "none"}
        what = FALLBACK_WORDS.get(call.kind, "a plain shot")
        banner = (f"AI fallback call (the engine hit an error): {what} ({coach.handle_words(call.cw)}, "
                  f"{coach.GAME_WEIGHT_LABELS[call.weight]}, {coach.broom_words(call.broom_x)})")
        self.client.send("panel", slot="ai", title="AI's call: a fallback",
                         lines=[f"The engine hit an error while choosing, so the AI throws {what} instead of a "
                                "searched call. The game goes on.",
                                "<i>The error is in the engine's window.</i>"])
        self.client.send("play", turn_id=msg["turn_id"], delay=self.display_delay, banner=banner, **payload)
        print(f"  end {st.get('end')} shot {st.get('shot')} (0-based): FALLBACK call ({what}) after an error", flush=True)

    def turn_is_stale(self, st: dict) -> bool:
        """Read what arrived while the AI was thinking (keeping it for the main loop): if the game
        moved to another stone meanwhile (you pressed Undo and took your last stone back), the
        AI's turn is over and its call must not be sent."""
        while True:
            try:
                self.backlog.append(self.client.inbox.get_nowait())
            except queue.Empty:
                break
        key = (st["end"], st["shot"])
        for m in self.backlog:
            if m.get("type") == "__closed":
                return True
            s2 = m.get("state") or {}
            if m.get("type") in ("state", "turn") and s2.get("started") and (s2.get("end"), s2.get("shot")) != key:
                return True
        return False

    def next_message(self) -> dict:
        if self.backlog:
            msg = self.backlog.popleft()
            if msg.get("type") == "__closed":
                raise BridgeClosed("bridge connection closed")
            return msg
        return self.client.recv(timeout=None)

    @staticmethod
    def busy_note(st: dict) -> tuple[str, str] | None:
        """Why a hint, a grade or a cloud cannot be given right now (None when it can): they are for a
        stone that is still to be thrown, on stones at rest."""
        if st.get("game_over"):
            return "The game is over", "Hints and grading are for a stone that is still to be thrown."
        if st.get("rocks_moving"):
            return ("Wait until the stones stop",
                    "Then press the key again: hints and grading need the stones at rest.")
        if st.get("end_complete"):
            return ("This end is over",
                    "Hints and grading are for a stone that is still to be thrown: start the next end first.")
        if st.get("r7_pending"):        # the stones may go back: the position is not settled yet
            return ("Choose the no-tick penalty first",
                    "Restore or leave decides where the stones lie. Then press the key again.")
        return None

    def on_ui(self, msg: dict):
        st = msg["state"]
        action = msg.get("action")
        if not st.get("started"):
            self.client.send("panel", slot="coach", title="No game in progress",
                             lines=["Hints and grading work once a game has started."])
            return
        if self.drills and action in ("next_drill", "retry_drill"):
            self.next_drill(retry=action == "retry_drill")
            return
        busy = self.busy_note(st)
        if busy is not None:            # nothing is graded, and a drill records nothing
            self.client.send("panel", slot="coach", title=busy[0], lines=[busy[1]], **self.drill_buttons())
            return
        sit = self.situation(st)
        hammer_team = sit.team == sit.hammer
        if sit.team in self.ai_teams or sit.team in self.heuristic_teams or sit.team < 0:
            self.client.send("panel", slot="coach", title="It's the AI's shot",
                             lines=["Hints and grading work on your own shots: press G or L when it's your turn."])
            return
        controls = msg.get("controls") or st.get("controls")   # (the state carries the same controls)
        if action == "hint":
            ranked = self.searcher.choose(sit, budget_s=self.think_s, top=12)
            # the three cards are compared side by side, so give them the same throws
            shown = self.searcher.rescore(sit, coach.distinct(ranked, 3), n=max(s.n for s in ranked))
            names = {s.call.name for s in shown}
            ranked = shown + [s for s in ranked if s.call.name not in names]
            self.client.send("panel", slot="coach", **coach.hint_panel(sit, ranked))
        elif action == "cloud":
            self.cloud(sit, st, controls)
        elif action == "lock_call":
            pt = self.searcher.path_table(sit)
            user = controls_to_call(controls)
            mine = infer_intent(pt, sit, user)
            read = self.read_lines(sit, pt, user, self.intent.get((st["end"], st["shot"])), controls)
            ranked = self.searcher.choose(sit, budget_s=self.think_s, extra_calls=[mine])
            me = next((s for s in ranked if s.call == mine), None)
            others = [s for s in ranked if s.call != mine]
            if me is None or not others:
                self.client.send("panel", slot="coach", title="Couldn't grade that call",
                                 lines=["The engine found nothing to compare it with. Press <b>L</b> again."],
                                 **self.drill_buttons())
                return
            others = sorted(others, key=lambda s: -s.wp)
            better_miss = None
            try:                      # your call with a better miss side, if there is one
                better_miss = self.searcher.better_miss_side(sit, me)
            except Exception as e:
                print(f"  miss-side check failed: {e!r}", flush=True)
            panel = coach.quiz_panel(sit, me, others, read=read, better_miss=better_miss)
            if self.drills and self.drill is not None:
                from . import drills
                # only the drill's own stone counts: after you throw it, L grades the next stone
                # in the game but must not go down as an attempt at the drill
                if st.get("shot") == self.drill["shot"]:
                    best = others[0] if others[0].wp > me.wp else me
                    named = read_name(read, mine.kind)
                    drills.record(self.drill["id"], coach.grade(best.wp, me.wp)[0], max(0.0, best.wp - me.wp), named)
                panel.update(self.drill_buttons())
            self.client.send("panel", slot="coach", **panel)

    def cloud(self, sit: Situation, st: dict, controls: dict):
        """Outcome cloud for the call in your controls: dots on the ice and a summary panel."""
        from . import cloud
        pt = self.searcher.path_table(sit)
        user = controls_to_call(controls)
        mine = infer_intent(pt, sit, user)
        read = self.read_lines(sit, pt, user, self.intent.get((st["end"], st["shot"])))
        res = cloud.sample(pt, sit, mine)
        sk = sit.skills[sit.team]
        self.client.send("cloud", points=res["dots"], colors=cloud.COLORS)
        self.client.send("panel", slot="coach",
                         **cloud.panel(res, mine, read_name(read, mine.kind), f"{sk.line}/{sk.weight}/{sk.sweep}"))

    def read_lines(self, sit: Situation, pt, user, intent, controls: dict | None = None) -> list[str]:
        """What call your settings are going for, and how your broom and weight compare with it.
        `controls` (the raw controls) adds a note when the broom was clicked up or down the sheet."""
        from .callread import broom_height_note, read_call, read_lines
        from .rules import delivered_index
        alive = sit.alive.copy()
        alive[delivered_index(sit.shot, sit.hammer)] = False
        try:
            rd = read_call(pt, sit.params(), sit.pos, alive, sit.team, user.weight, user.cw, user.broom_x, intent,
                           shot=sit.shot, hammer=sit.hammer)
            lines = read_lines(rd, pt, sit.pos, alive, user.weight, user.cw, user.broom_x) if rd else []
            note = broom_height_note(controls) if lines else None
            if note:                    # under the read, above the "not what you meant?" tip
                tip = len(lines) - 1 if lines[-1].startswith("<i>Not what you meant") else len(lines)
                lines.insert(tip, note)
            return lines
        except Exception as e:          # the read is a nice-to-have: never lose the grade over it
            print(f"  call read failed: {e!r}", flush=True)
            return []

    def on_r7(self, msg: dict):
        if not msg.get("victim_is_ai"):
            return
        # v1: keep whichever position scores better for the victim right now
        st = msg["state"]
        victim = msg["victim"]
        from .physics import Position
        now = Position.from_state(st)
        before = Position()
        for t, n, x, y in msg["before"]:
            i = t * 8 + n
            before.pos[i] = (x, y)
            before.alive[i] = (y <= 120.0) and (-6.54 < x < 6.54) and (y > -6.46)
        shooter = msg["offender"] * 8 + msg["shot"] // 2
        before.alive[shooter] = False
        keep = signed_score(now.pos, now.alive, victim)
        restore = signed_score(before.pos, before.alive, victim)
        self.client.send("r7_choice", choice="restore" if restore >= keep else "leave")

    def on_shot_result(self, msg: dict):
        key = (msg["end"], msg["shot"])
        team = msg["team"]
        if team in self.ai_teams or team in self.heuristic_teams:
            return
        st = self.pre_state.get(key)
        dv = self.delivered.get(key)
        if st is None or dv is None:
            return
        from .feedback import feedback
        from .physics import Position
        sit = self.situation(st)
        before = Position.from_state(st)
        shooter = team * 8 + msg["shot"] // 2
        before.alive[shooter] = False
        lines = feedback(self.searcher.path_table(sit), sit.params(), before, shooter, dv["call"], msg,
                         self.intent.get(key))
        self.client.send("panel", slot="coach", **coach.feedback_panel(lines))

    def game_summary(self):
        """Game over in a game you played against the AI: build the game summary page from the log
        (engine.summary: about a second, no search) and open it in the browser. It runs in its own
        process, so nothing it does can stop the engine."""
        if self.log_path is None or self.drills or len(set(self.ai_teams)) != 1:
            return
        import subprocess
        subprocess.Popen([sys.executable, "-m", "engine.summary", str(self.log_path), "--open"], cwd=str(ROOT),
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        self.client.send("panel", slot="coach", title="Game summary",
                         lines=["Your game summary is opening in your browser: your own calls against the AI's cards, "
                                "your broom and weight habits, your Undos, and rules for your next game.",
                                "<i>To see it again later, double-click Game Summary.command.</i>"])

    def handle(self, msg: dict) -> bool:
        """One message from the bridge. True = stop (testing mode: the game is over)."""
        t = msg.get("type")
        # What the bridge queued while the engine was away comes back flagged `replayed`, in its
        # original order: keep the books (positions, deliveries, results), but answer nothing.
        # No panel, no status, no call: the moment has passed.
        replayed = bool(msg.get("replayed"))
        st = msg.get("state") or {}
        if t in ("state", "turn", "ui") and st.get("started"):
            if t != "ui" and not replayed:
                try:                    # keep the bridge's sweep model current (ice / sweepers)
                    model = sweep_model(Situation.from_state(st))
                    if model != self._sweep_model_sent:
                        self.client.send("sweep_model", **model)
                        self._sweep_model_sent = model
                except Exception:
                    pass
            self.note_state(msg)
        if t == "state" and msg.get("reason") == "drill_ready" and not replayed:
            try:
                self.drill_ready(st)
            except BridgeClosed:
                raise
            except Exception:
                self.report_error("drill setup")
                self.coach_error("next_drill")
        if t == "intent":
            self.intent[(msg["end"], msg["shot"])] = (msg["x"], msg["y"])
        elif t == "delivered":
            self.delivered[(msg["end"], msg["shot"])] = msg
        elif t == "shot_result":
            if not replayed:
                try:
                    self.on_shot_result(msg)
                except BridgeClosed:
                    raise
                except Exception:       # feedback must never stop the game
                    self.report_error("feedback")
        elif t == "end_result":         # (comes again, with the new score, if the last stone is retaken)
            print(f"end {msg['end'] + 1}: {msg['scores']} total {msg['totals']}", flush=True)
        elif t == "game_over":
            print(f"game over: {msg['totals']}", flush=True)
            self.game_over = msg
            if self.heuristic_teams:   # testing mode
                return True
            if not replayed:
                try:
                    self.game_summary()
                except BridgeClosed:
                    raise
                except Exception:       # the summary is a nice-to-have: the engine keeps running
                    self.report_error("the game summary")
        elif t == "error":
            text = str(msg.get("msg"))
            # "stale ...": a play for a turn that had changed (a retake during the AI's think)
            if not text.startswith("stale") and "stale or unexpected turn_id" not in text:
                print("bridge error:", msg.get("msg"), flush=True)
        elif t == "r7_violation":       # answered even when replayed: the bridge ignores a late choice
            try:
                self.on_r7(msg)
            except BridgeClosed:
                raise
            except Exception:
                self.report_error("the no-tick choice")
                if msg.get("victim_is_ai"):
                    self.client.send("r7_choice", choice="restore")
        if replayed:
            return False
        if t == "turn":
            self.on_turn(msg)
        elif t == "ui":
            try:
                self.on_ui(msg)
            except BridgeClosed:
                raise
            except Exception as e:      # tell the player, keep running
                self.report_error("the coach request")
                self.recover(e)
                self.coach_error(msg.get("action"))
        return False

    def run(self):
        self.configure()
        while True:
            try:
                msg = self.next_message()
            except BridgeClosed:
                print("bridge closed")
                return
            try:
                if self.handle(msg):
                    return
            except BridgeClosed:
                print("bridge closed")
                return
            except Exception:           # one bad message must not end the game
                self.report_error(f"handling a '{msg.get('type')}' message")


def start_drills(client: BridgeClient, eng: "Engine", hello: dict, force: bool) -> int:
    """Start the drill game (Blue holds the hammer, both teams at your skill) and the first drill."""
    from .noise import Skill
    if hello.get("game_started") and not force:
        print("A game is already in progress in the window. Drills start a new game: close the game "
              "window (or finish the game) and run the drills again.", flush=True)
        return 2
    client.send("get_options")
    opts = client.wait_for("options", timeout=15)
    val = lambda name: int((opts.get(name) or {}).get("value", 4))   # noqa: E731
    mine = [val("DropdownThrower1Line2Sigma"), val("DropdownThrower1Weight2Sigma"), val("DropdownSweeper1Strength")]
    opp = [val("DropdownThrower2Line2Sigma"), val("DropdownThrower2Weight2Sigma"), val("DropdownSweeper2Strength")]
    eng.drill_skills = (Skill(*mine), Skill(*opp))
    print(f"drills: your skill {mine}, opponent {opp} (from the menu's Yellow / Blue settings)", flush=True)
    eng.configure()
    if not hello.get("game_started"):
        client.send("start_game", skills=[mine, mine], scenario="Positions A;B")
        client.wait_for("game_started", timeout=30)
        time.sleep(1.0)                 # let the first rock settle in the hack
    eng.next_drill()
    eng.run()
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ai-team", default="blue", choices=["yellow", "blue", "both"])
    ap.add_argument("--opponent", default="human", choices=["human", "heuristic"],
                    help="who plays the other team (heuristic = built-in policy, for testing)")
    ap.add_argument("--think", type=float, default=8.0, help="seconds per AI decision")
    ap.add_argument("--delay", type=float, default=2.5, help="seconds the AI's call is shown before it throws")
    ap.add_argument("--launch", action="store_true", help="start the game window")
    ap.add_argument("--headless", action="store_true", help="start the game in batch mode (testing)")
    ap.add_argument("--start", action="store_true", help="start a game automatically (testing)")
    ap.add_argument("--skills", default="4,4", help="skill index for yellow,blue when --start")
    ap.add_argument("--timescale", type=float, default=1.0)
    ap.add_argument("--auto-sweep", action="store_true",
                    help="sweep your team's draws automatically toward the called weight (focus on calls)")
    ap.add_argument("--drills", action="store_true",
                    help="drill session: no AI opponent; positions from your games, classics and practice "
                         "(R retries, J moves on). Start it with the game at its start screen.")
    ap.add_argument("--force", action="store_true", help="with --drills: even if a game is in progress")
    ap.add_argument("--drill-set", choices=["all", "late"], default="all",
                    help="with --drills: every drill, or only the last four stones of an end")
    args = ap.parse_args(argv)
    if args.drills:
        args.ai_team = "none"

    ai = [] if args.ai_team == "none" else [0, 1] if args.ai_team == "both" else [TEAM_NAMES[args.ai_team]]
    heur = []
    if args.opponent == "heuristic":
        heur = [1 - ai[0]] if len(ai) == 1 else [0]
        ai = [t for t in ai if t not in heur] or [1]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    log = ROOT / "data" / "games" / f"game_{stamp}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    proc = None
    if args.headless:
        proc = launch(headless=True, log_file=ROOT / "build" / f"player_{stamp}.log")
    elif args.launch:
        if running():       # a game window is already open: just (re)connect to it
            print("game window already open: connecting to it", flush=True)
        else:
            proc = launch(headless=False, log_file=ROOT / "build" / f"player_{stamp}.log")
    client = BridgeClient(log_path=log).connect(timeout=120)
    humans = [t for t in (0, 1) if t not in ai and t not in heur]
    eng = Engine(client, ai, args.think, 0.0 if args.headless else args.delay, heur,
                 auto_next_end=(bool(heur) or not humans) and not args.drills,
                 auto_sweep_teams=humans if args.auto_sweep else [], drills=args.drills,
                 drill_set=None if args.drill_set == "all" else args.drill_set)
    eng.log_path = log
    try:
        hello = client.wait_for("hello", timeout=30)
        if args.drills:
            return start_drills(client, eng, hello, args.force)
        print(f"connected; AI plays {[('yellow', 'blue')[t] for t in ai]}"
              + (f", heuristic plays {[('yellow', 'blue')[t] for t in heur]}" if heur else "")
              + f"; logging to {log.name}", flush=True)
        if args.start:
            sy, sb = (int(x) for x in args.skills.split(","))
            client.send("start_game", skills=[[sy, sy, sy], [sb, sb, sb]])
        if args.timescale != 1.0:
            client.send("timescale", value=args.timescale)
        eng.run()
    except KeyboardInterrupt:
        pass
    finally:
        eng.searcher.close()
        # A headless test game is closed with the engine; a game window stays open, so the engine
        # can be restarted (e.g. after an update) and reconnect to the game in progress.
        if proc is not None and args.headless:
            try:
                client.send("quit")
            except Exception:
                pass
            time.sleep(1.0)
            stop(proc)
        client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Status and next steps

## Done

- **M0–M4**: decompile and spec, patched app + bridge, physics replica (calibrated against the game),
  engine v1 (call library, noise-aware search, win-probability tables), in-game coach (hints, call
  quiz with the call read, broom & weight feedback, no-tick prompt).
- **Sweep controller fix (2026-12-09)**: the AI (and auto-sweep) dead-reckons its own sweeping between
  the sweepers' 3-second weight reads. Draws went from 8–22% made to ~94% at skill 2/1/1/1
  (`docs/CALIBRATION.md`).
- **Shots found by simulation**: doubles, triples, runbacks, raise takeouts, hit and roll behind
  cover, raises to a named spot, splits, ticks (no-tick rule respected), each with its broom window
  (`engine/combos.py`), in the AI's candidates, the call read and the grading.
- **M5, learned evaluation**: value networks per shot (backward induction on FASRC). First trained
  2026-12-09 01:30 under the sweep bug; **retrained 2026-12-09 evening** with the fixed sweeping, doubles
  and runbacks in the candidate set, and twice the data (80k positions per shot); **round 2**
  (installed 2026-12-10 02:36) adds the finer plays (rolls to cover, raises to a spot, splits, ticks)
  to the candidate set. Round 1 is kept in `data/m5_models_new`.
- **Win-chance table from the models (2026-12-10)**: `engine/wp.py` `NetWinProb` builds the game's
  win-probability table by backward induction over the ends from the start-of-end model, for the two
  teams' own skills, the ice and the score, replacing the hand-set elite/club table (now only the
  fallback when there are no models). At Expert it lands on the real elite numbers; at
  Beginner-Intermediate the end plans change (`docs/STRATEGY_AUDIT.md` §2.1), and the coach's
  game-plan reason now follows the end goal ("score", not "score 2+", when a single is good).
- **End odds next to the win % (2026-12-11)**: each hint card shows how this end goes as four tiles
  (score 2+ / take 1 / blank / stolen), with the difference from #1 when it's 3+ points, coloured by
  whether it helps you; the BETTER card after grading shows the difference from your call. Win gaps
  under 0.5% read "level with #1", otherwise "x.x% behind #1". The three hint cards are re-scored on
  the same 128 throws (`Searcher.rescore`). Sampling noise on a difference between two cards is about
  1.4 points for the end odds and 0.2 for win chance at Beginner-Intermediate.
- **Miss side, near-ties and reply lookahead (2026-12-12; trimmed 2026-12-13, see the per-decision test
  below: near-tie rule off, lookahead on stone 15 only)** (`engine/search.py`): the 3 finalists are
  tried with the other 8 line / weight tolerance settings (screened on the shared 48 throws, then
  confirmed on 128 fresh throws by more than twice the noise of the paired difference, which runs from
  ~0.1 point early in an end to ~1.5 on the last stones); calls within 0.5 win-chance points are level,
  and a level call 10+ points easier to make goes first; on stones 13–15 the finalists' values add the
  average correction from searching the opponent's best reply on 12 of the 128 throws (a difference
  estimator; on stone 15 the reply is the exact last stone). In test positions the model was off by 2–5
  points before the last stone and by up to 13 points before stone 15. The reply search agrees with a full search within ~1 point;
  decisions on stones 13–15 take ~1.5–4 s. The coach names each card's miss side, says when a
  non-default one gains, tells you when your own call would gain from another miss side, and notes
  when the numbers include the reply.
- **Retakes (2026-12-12)**: the game's Undo now works in match games on purpose (you had been using it
  as retakes); the other buttons stay locked, now reliably (the lock missed buttons that were hidden when
  it first ran). The bridge flags a retake and reports the retaken stone's result (it never did: the
  re-thrown stone had no result, so feedback and reviews used the first throw); the engine drops an AI
  think that a retake made stale. `tools/bridge_retake_check.py` checks all of this against a headless
  copy of the game (8/8).
- **Late-end drills (2026-12-12)**: `Late-End Drills.command`, `python -m engine.drills late`: your own
  stone 13–16 positions that cost 1+ point, plus self-play positions from ends 6–8 and extra ends at your
  skill where the best call beats the third-best by 2+ points.
- **Head-to-head harness (2026-12-12)**: `engine/match.py` plays full games in the replica between
  engine settings (paired games on the same throws, colours swapped) and checks calibration;
  results in `docs/HEADTOHEAD.md`. First run (132 games at your skill and ice): the value models beat
  v1 by +2.2 points a game (95% range +0.5 to +3.8; 62% of games); the 2026-12-12 refinements against
  the models alone: +0.8 points a game (−0.8 to +2.5), no measurable difference yet. In self-play the
  coach's win chances are calibrated: every 10% bin within 5 points of its prediction and inside its
  range; Brier score 0.18 (a coin flip: 0.25).
- **Per-decision test of the refinements (2026-12-12)**: `engine/ablation.py`, results in
  `docs/REFINEMENTS.md`. The live AI played itself (12 games, 1536 decisions at your skill and ice); at
  each decision the position was also searched with each refinement alone, and every changed call was
  rescored on 1024 new throws (two-ply on stones 13–15). Per team per game: miss side **+1.5%** win
  chance (95% range +1.1 to +1.9), reply lookahead +0.2% (−0.2 to +0.6), near-tie rule **−2.3%** (−2.9
  to −1.7), all three −0.1%: the near-tie rule gives back what the miss side gains. The lookahead
  doesn't pick better calls (it claimed +0.57 points when it changed one; the rescoring found +0.04),
  but it makes the win chance the coach shows on stone 15 more accurate: without it the shown number
  was 1.7 points too high on average (typical error 2.1), with it 0.8; on stones 13–14 the difference
  is small (0.7–1.0 vs 0.3–0.4). Applied 2026-12-13: near-tie rule off by default (the coach still
  says when a level call is easier to make, without putting it first), lookahead on stone 15 only.
- **Coach overlay and cover guards (2026-12-13)**: the overlay folds to a bar with Hint and Grade at
  every new turn (M; *fold between turns*) and sizes with , . / A−/A+ / dragging ↔ (remembered; the keys
  were [ ] until 2026-12-17), cards
  scrolling when they don't fit, and it hides while stones move so the path stays visible (M/O bring it
  back for that throw; *hide while stones move*). The call library and the call reader (L) have cover guards ("guard our
  Y3", on the stone's line from the hack); the reader used to snap them to "centre guard".
- **Overlay scroll error fixed (2026-12-17)**: since the 2026-12-13 scrolling change, the frame in which the
  cards stopped fitting threw `InvalidCastException` in `GUILayout.BeginScrollView` (58 times in the two
  games played with it; one frame without cards each time). The scroll decision is now made on the Layout
  event and kept for the event it lays out (`Bridge.OnGUI`, `_scrollsNow`).
- **Audit fixes, bridge (2026-12-17)** (`bridge/src/Bridge.cs`, `GameAccess.cs`; the findings are in the
  audit section below):
  - **Last-stone retakes**: the same stone ready in the hack again after a delivery is a retake, so an
    Undo after an end's last stone is seen: state, delivery, result and end result are reported again,
    your auto-sweep runs, and the AI throws its own last stone again. The end's score is cleared until
    it is scored again (the game kept the old score when the re-throw blanked the end).
  - **Calls stay as written**: a loaded card, `show_call`, the AI's call on display and a retake are
    held for 6 frames against the game's broom script (`HoldCall`). A retake starts from your call as
    thrown, tolerances included (the game's Undo drops them).
  - **Stale AI calls**: a `play` for a turn that has gone is refused ("stale play"), so it can no longer
    land in your controls after an Undo; one that arrives before the rock is ready is kept, not dropped.
  - **Keys**: overlay size is on `,` and `.` (`[` and `]` move the game's broom).
  - **THROW** is locked while the sheet turns at the start of a game or end.
  - **Overlay**: button actions run after the GUI pass they were pressed in; the size grip keeps its
    control id; the click shield pauses `DragSheet` every frame and turns the cameras' mouse events off
    while the pointer is over the overlay; right-click targets are not taken through the overlay.
  - **No-tick**: an Undo voids a pending choice, the snapshot is taken again after a restore, and an
    unanswered violation is sent again when the engine reconnects.
  - **Sweeping**: the weight control is held at the thrown weight while stones move (the game computes
    the sweepers' read from it), and an AI team's stop is forced when its Shift key is held.
  - **Engine restarts**: the messages that record the game are kept while the engine is away (up to
    400) and replayed, marked `replayed`, when it reconnects.
  - Smaller: the end rotation counts as busy for the frame-rate policy; `screenshot` writes `.png`
    only; the launchers also rebuild when the patcher or the build script changed.
  - Checked with `tools/bridge_retake_check.py` (headless, 32 checks: the old build passed 10 of the
    first 17 and stopped at the unseen last-stone retake; the new one passes 32) and
    `tools/overlay_click_check.py` (windowed: one `ArgumentException` per button press the old way, none
    now). Not testable without a real mouse and keyboard, so by code review only: the click shield, the
    `,` `.` keys, the weight hold and the forced sweep stop.
- **Audit fixes, engine (2026-12-17)** (`engine/`, 12 new tests, 35 in all):
  - **Position a stone is graded in**: the latest state before its delivery (`Engine.note_state`,
    the same rule in `review.load`, which the drill builder reads through), so feedback, the review
    and game drills are right after an Undo of the AI's stone, a no-tick restore or a last-stone
    retake. A retake also clears the delivered call and the right-click target. In the old logs 13
    of 332 graded stones had been graded on a stale position.
  - **Names**: a roll says where the shooter goes (they were swapped); a hit on your own stone reads
    "clear our guard Y3" / "hit our own Y3 and stay"; Backline+ is the heaviest tap and Hack weights
    read and grade as hits (`constants.TAP_MAX_INDEX`).
  - **Tap-back make %**: made = their stone a foot or more further back, or out of play (a perfect
    tap on a house stone used to count as a miss). A raise of your own stone still needs it in play.
  - **Broom height**: the game throws on x·126/(126−y); controls, delivered calls and the attempted
    broom are read on the tee line (`constants.tee_broom`), with a note in the L panel and the
    feedback when that differs by half an inch or more (1% of your throws were off by 1 in or more).
  - **Rules warnings** on plain hits, peels and taps: the 5-rock rule, and the no-tick rule for a
    centre-line guard left in play off the line.
  - **One grading rule** (`coach.grade`): L panel, drill records, review and drill builder.
  - **Classic drill notes** c21, c22, c24 reworded to match their stones (checked in a test).
  - **Never stops mid-game**: every message is handled inside `Engine.handle`; the AI retries a failed
    search once (2 s, fresh workers if one died) and then throws the rollout policy's call with a
    fallback banner; a failed G / L / X says so and names the key. G / L / X while stones move, after
    the end, or with a no-tick choice open give a short note and grade nothing; a drill records only
    its own stone.
  - **Bridge protocol**: `replayed` messages are recorded but not answered; a repeated result for a
    retaken last stone replaces the first; "stale" errors are expected and not printed; the client
    now closes its connection for real (`BridgeClient.close`).
  - **No stray workers**: if the engine is killed (not closed), its search workers used to wait for
    ever, each holding the models in memory. Each worker now watches for its parent and exits within
    about 2 s (`search._ignore_sigint`; checked by killing an engine with 3 workers: none left).
  - The AI's choices are unchanged: 9,588 candidates over 64 positions are the same shots in the same
    order (2,185 renamed). End to end, one headless end of the real engine against the new bridge
    passed: hint, grade, an Undo during the AI's think, an engine restart with a stone on its way,
    and a retake of the AI's last stone.
- **Runs from any folder (2026-12-19)**: moved out of the temporary folder the first sessions used.
  - The launchers and both build scripts already worked from their own location. A full rebuild in a
    copy under another folder name (with a space) gave 0 errors and a valid signature; the bridge
    DLL's hash changes with the folder (its debug path is inside), its size does not.
  - The Python environment's helper scripts (`.venv/bin/pip`, `pytest`, `numba`, and `activate` for
    bash and zsh) named the first folder; they now find their own. Checked from a copy under another
    folder name: `pip`, `pytest` and `activate` resolve there and the 35 tests pass. `activate.csh`
    and `activate.fish` still name the first folder (unused).
  - The fix round's end-to-end checks moved from a temporary folder into `tools/`: `e2e_smoke.py` (one
    end of the real engine), `drill_smoke.py` (a drill session), `worker_orphan_check.py`. With
    `bridge_retake_check.py` (32/32) they all pass against the project's own test copy,
    `build/test/Chess On Ice AI Test.app`, rebuilt with the current bridge by
    `build/test/build_test_app.sh`. The README lists the commands.
  - **What the app's move leaves out**: it copied every file byte for byte (the two game copies'
    signatures verify) except `.venv` and `.git`, and it reset every file's time. So after such a
    move: copy `.venv` over (or rebuild it: `requirements.txt` matches `pip freeze --local`), and
    `touch` the installed `CurlingBridge.dll`, because the launchers rebuild the game copy when a
    source is newer than it (a rebuild also works, it is just not the build that was tested). Both
    done in `Desktop/curling AI`; the two 440 MB debug logs from 12-09 were deleted there.
- **Power (2026-12-12)**: the bridge paces the game (it ran flat out before): 60 fps while stones move,
  the AI throws or you use the game; after 2 quiet seconds 20 (drawing 10) in front, 10 behind other
  windows. At the start screen the game's energy impact went from 13 to 3–4 (CPU 20% to about 10%).
  Long local runs pause on battery (`engine/power.py`).
- **M6**: post-game review (`engine/review.py`), **drills** (`Drills.command`, `engine/drills.py`:
  your games' costliest shots, 24 classics, practice positions; stats in `data/drills/stats.json`),
  **outcome clouds** in the game (X), **skill matching** (`dashboard/skill-match.html`,
  `engine/skillmatch.py`).

## Next

1. **Measure the trimmed AI**: the per-decision test predicts about +2% win chance a game over the
   2026-12-12 AI (near-tie rule off, lookahead on stone 15 only); a short `engine/ablation.py` run with
   the live settings, or head-to-head games, would confirm it.
2. **No-tick choice by search**: when the opponent breaks the no-tick rule, the AI picks restore / leave
   by the current score, not by the value of each position.
3. **Strategy suite as a test**: `tools/strategy_check.py` prints the AI's call in each classic drill;
   pin the textbook ones (must-steal centre guard, blank with hammer when tied late...) as regression
   tests once the new models are in.
4. **Next training round: stone relationships, from the AI's own play**: give the value model what each
   stone is to the others (shot / counting, covered by which guard, backing behind it, frozen to) as
   pairwise features or attention between stones; today it reads each stone alone, and a guarded shot
   stone late in the end looked 4.6 points worse to it than playing it out showed
   (`docs/STRATEGY_AUDIT.md` §5). Positions reached by the AI instead of the rule-based
   policy, and more throws per candidate when picking the training targets. Draw each position's game
   situation from the model table (`wp.win_table` on the previous round's models) instead of the
   hand-set one in `selfplay.random_setting`, so the nets learn the end values they are used with
   (one more step towards a fixed point; today they extrapolate from the hand-set values).

## Audit 2026-12-17

Two code reviews plus the three full games of 2026-12-13 (192 of your stones, 97 re-throws) found bugs
in the plumbing and in what the coach says; none made the AI pick a worse call. All of them were fixed
the same day (see "Audit fixes" under Done). Left open on purpose, or found while fixing:

- "Raise" of one of your own stones in the house at Backline+: a perfect throw knocks it out, so it
  still counts as not made. A lighter candidate weight would fix it, and that changes the AI's
  candidates (next training round).
- A search worker that hangs (rather than dies) still blocks the AI's turn: there is no time-out.
- With the near-tie rule switched on (it is off), the new tap-back make % would favour taps more.
- `engine.review` and the drill builder read a drill session's log as if it were a game.
- `engine/replay.py` (calibration) chains each stone from the previous result: in logs from before
  2026-12-17 a retake or a no-tick restore gives one wrong sample each.
- By code review only (they need a real mouse and keyboard): the overlay's click shield, the `,` `.`
  keys, the weight hold while stones move, and the forced sweep stop.

What the games showed (scripts were in the session scratchpad):
- The grader is honest: the gap it shows averaged 0.45%, re-measured on 768 fresh throws 0.44%; one
  grading resolves a gap to about 0.04% (median). Make % shown matched what happened (yours 23.0% vs
  22.9% over 192 first throws; the AI's 23.3% vs 20.4% over 201).
- At Beginner-Intermediate the choice of call matters little: 77% of all library calls grade
  Excellent or Good (same positions tied at 2/1/1/1: 58%, and 9% on stones 13–16). Your calls: 97%
  Excellent or Good, better than 89% of the options (median), 0.46% a stone behind the best, which
  still adds up to 23–37 win-chance points a game. 78% read "Excellent" with no number shown.
- Opening guards: level on stone 1, about 0.9% each with hammer on stones 2 and 4 at this skill; at
  2/1/1/1 the AI ranks the same guards in its top 12% and the draws lower.
- Never used: outcome cloud (X), the post-game review (no launcher), skill matching; drills twice.

Ideas, in the order suggested: show the gap in tenths, how much the stone matters
and a running game total; a first-call scorecard and an automatic post-game summary with the costliest
calls and a drill button; check the skill setting against the real team; the AI's likely reply to your
call ("then what?"); a practice-this-shot mode in place of retakes; then the training round below.

## Known limitations

- Each AI decision takes ~0.4–2 s on 10 cores, plus ~0.4 s for the shot scans; ~1.5–4 s on stone 15
  (reply lookahead).
- In a drill the game's own scoreboard isn't updated to the drill's score; the coach panel shows it.
- The physics replica matches the game's free flight exactly and collisions closely; make rates agree
  within the statistical error (`docs/CALIBRATION.md`).

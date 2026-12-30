# Curling AI for Chess On Ice

A skill-aware AI skip that plays inside **Chess On Ice 4.2** (free simulator from
ChessOnIce.ca) and coaches you while you play. The AI always makes the best call
*for its players' skill* (the game's own per-team error settings), and so does its coaching.

The original app is never modified: `tools/build_app.sh` builds a private patched copy in
`build/Chess On Ice AI.app` that loads a small bridge plugin. Don't redistribute the copy.

## Play a game against the AI

One-time setup (already done on this Mac): `brew install dotnet`, `dotnet tool install -g ilspycmd`,
and a Python venv with `numba`, `UnityPy`, `pytest`.

Double-click **`Play vs AI.command`** in this folder, or run:

```bash
.venv/bin/python -m engine.server --ai-team blue --launch
```

The game window opens. Choose skill levels and ice on the start panel, then press **Start Game**.
The AI's players throw with the Blue skill you pick there, and it plans with both teams' settings.
Stopping or restarting the engine leaves the game window (and the game in progress) open; running
`Play vs AI.command` again reconnects to it instead of opening a second window. Stones thrown while
the engine was away are recorded when it reconnects (they get no feedback panel).
You skip **Yellow (Team A)**; the AI skips **Blue (Team B)**. Throw exactly as in the normal game:
- set the broom (click the ice, or use the Broom dropdowns or slider);
- choose the weight, tolerances and handle under Shot Call;
- press **THROW** or Return;
- sweep with your team's Sweep button, or hold Left Shift (Yellow) / Right Shift (Blue).

**Retakes:** the game's **Undo** works in match games, so you can take your stone back and throw the
call again (Re-Sweep, Random Throw, Auto and Demo stay locked). The retake starts from your call exactly
as you threw it: broom, weight, handle and both tolerances (the game's own Undo dropped the tolerances
and could flip the handle). The last stone of an end can be retaken too, and the end is then scored
again from the re-throw. If the AI was already thinking, it drops that call and thinks again once your
stone has stopped. The retaken throw is the one that counts: it gets its own feedback, and the review
grades the call you threw last and notes the retake.

**Battery:** the game used to run flat out even when nothing moved. It now runs at 60 frames a second
while stones move, the AI throws or you use the game, and after 2 quiet seconds at 20 (drawing 10)
with the game in front, 10 behind other windows; physics and sweeping keep their own fixed rate. At
the start screen this cut the game's energy impact (Activity Monitor) from 13 to 3–4, CPU from 20% to
about 10%. The player log notes what it drew each minute. The AI engine uses no power between its
turns. Long test runs (`engine/match.py`, `engine/ablation.py`) pause while the Mac is on battery and
carry on once it is plugged in.

To watch the AI play itself, double-click **`Watch AI Demo.command`**. Options: `--ai-team yellow`,
`--think 8` (seconds per AI decision), `--delay 2.5` (how long the AI's call stays in the game's
controls before it throws), `--auto-sweep` (sweep your draws for you so you can focus on calls).

## Game summary

When a game against the AI ends, a **game summary** opens in your browser by itself (the coach panel says
so). To see the summary of your latest game again, double-click **`Game Summary.command`**, or for any game:

```bash
.venv/bin/python -m engine.summary data/games/game_XXXX.jsonl --open
```

It is built from the game's log alone, so it takes a few seconds and no heavy computing (fine on
battery). The page is saved next to the log as `game_XXXX.summary.html`. It shows:

- **Rules for your next game**: what repeats in your own calls, each with the stones it comes from: the
  type of shot ("look for the draw before you call the hit"), where in the end your costly calls come
  (with or without the hammer; stones 1–5, 6–11, 12–16), your broom against the coach's line, the weight,
  the miss side, blocked paths and the free-guard rules. A rule needs the same pattern at least twice, or
  one call that cost 7% or more. Below it, the same rules across your last 5 games.
- **Your calls and the AI's**: your *own* call on a stone is the first one you set, before the coach
  showed an answer; it is graded apart from what you *threw*, which may be that call, the same shot with
  the broom or weight moved after the coach's read, a different shot, or an AI card you loaded. The grades
  are the ones the coach gave when you pressed L, so a stone thrown without L has none.
- **Line and weight**: for calls lined up on a stone (come-arounds, freezes, hits, taps), how far your
  first broom was from the coach's line and which way (narrow = not enough ice, wide = too much), what you
  threw, and every time you re-set the broom after a read (toward the coach's line or away from it); draw
  weight against the weight the call needed, the hit weights you choose, and the miss sides the coach
  preferred.
- **Undo**: presses, how many of your stones (and the AI's) were thrown again, ends replayed, and whether
  a retake kept the call or changed it.
- **Stone by stone**: every stone with your own call as the coach read it, its grade, the coach's better
  call, and what you threw.

For a deeper regrade of every stone with a fresh search (about 10 minutes of heavy computing, so plug
the Mac in first), there is still `.venv/bin/python -m engine.review data/games/game_XXXX.jsonl`.

## Drills

Double-click **`Drills.command`** (with the game window closed). It opens the game, starts a drill
game with your start-screen settings (Yellow = your skill, Blue = the opponent's) and puts the first
position on the ice. For each drill: set your call, press **L** to have it graded (the read of your
broom and weight included), throw it if you want to practise the shot, then **R** to retry or **J**
for the next drill (or the buttons on the panel). **G** still peeks at the hints.

For the last four stones of an end, where calls cost the most, double-click **`Late-End Drills.command`**:
the same drills, but only stones 13–16. That includes your own late-stone positions that cost win chance,
plus positions from ends 6–8 and extra ends at your skill where the choice matters (the best call beats
the third-best by 2+ points). The first run builds the set (`python -m engine.drills late --n 30`, a few
minutes); delete `data/drills/late.json` to rebuild it after more games.

Drills come from these places, worst-first and new-first:
- **your games**: every shot you threw is re-graded by the current engine and the ones that cost the
  most win chance become drills (`.venv/bin/python -m engine.drills build`, ~10 min);
- **classics**: 24 standard situations (5-rock openings, two centre guards, must-steal ends, blank or
  take one, last-stone draws, runbacks, raises, ticks, hit and hide...);
- **practice**: random realistic positions at your skill (`python -m engine.drills practice --n 30`).

Your results are kept in `data/drills/stats.json`; `python -m engine.drills list` shows them. In a
drill the game's scoreboard is not used: the panel shows the drill's end, score and hammer, and the
grading uses them. The team colours follow the hammer (Blue always has it in a drill), so you may
throw Blue.

## Skill matching: make the game's skill your team's

Open **`dashboard/skill-match.html`** in a browser. Enter how your real team throws (out of 10: draws
to the button that finish in the four-foot, open hits made, optionally usable centre guards) and how
far your sweepers can carry a light draw. It finds the game's Line / Weight / Sweeper settings whose
make rates match (every setting simulated on your ice with the AI's own execution and sweeping
model), with a heatmap of all settings. Set your team to CUSTOM with those values on the start screen
so "best for your skill" means your team. For reference, at 6 ft of sweeping the presets make these
draws to the four-foot / open hits: Advanced 89% / 100%, Intermediate 58% / 76%, Beginner 30% / 47%.
Rebuild it for other ice with `.venv/bin/python -m engine.skillmatch --ice 18,25,34,0` (15 s).

### Coach controls (overlay at the top of the screen)

| Input | What it does |
|---|---|
| **G** or the Hint button | Top 3 calls for your shot: win %, make %, and **how this end goes** as four tiles under each call (score 2+ / take 1 / blank / stolen, or steal / force to 1 / blank / give up 2+). Cards 2 and 3 show each tile's difference from #1 when it's 3+ points (green = better for you, red = worse, grey = middle results), and say "level with #1" when the win chances are within 0.5% (and whether it is 10+ points easier to make; the best call still goes first, as the AI plays it). Each card names its **miss side** (the game's Line / Weight tolerance: "miss light", "miss heavy and wide"; wide = outside the broom, narrow = inside), and says so when a side other than the game's default gains win chance. On stone 15 the numbers allow for the other team's best reply. The three cards are scored on the same simulated throws, so the numbers compare fairly. While hint or grading cards are up, the AI's last call shrinks to one line |
| **L** or Lock my call | Set your broom, weight, tolerances and handle first, then press L: your exact call is ranked against the best ones and graded (excellent / good / inaccuracy / mistake / blunder, by win % lost, scaled up in lopsided games; the post-game review and the drills use the same grades). It also **reads which call you're going for** (draw to the button, come around Y2, guard our Y3, freeze, tap, hit and roll, peel…) and says whether your broom and weight are right for it, with the exact settings if not. If another miss side (Line / Weight tolerance) would be worth more with the same call, it says which and by how much. A plain hit, peel or tap that the 5-rock or no-tick rule would undo gets a warning. Brooms are named where the line crosses the tee line: if you clicked the ice up or down the sheet, it says where that broom is thrown |
| **Right-click** the ice (or Option-click) | Marks your intended target (a spot, or a stone to hit) without moving your broom; it replaces the read for L and for the after-throw feedback. After every throw you get the miss split into your call (broom & weight vs the read or marked call) and the execution (how far the throw went off your broom and weight) |
| **Click a card** | In the hint panel (or the BETTER card after grading, whose tiles show the difference from your call): loads that call into your Shot Call controls (broom, weight, tolerances, handle), ready to check and throw |
| **X** | **Outcome cloud** for the call in your controls: 120 throws at your team's skill (the same error and sweeping model the AI plans with), one dot per throw where your stone stops (green = made, amber = missed, red = their stone left in play for takeouts), plus make %, how the misses go (short / long / left / right) and how often the target goes out. Press X again to hide; it also clears when you throw |
| **G**, **L** or **X** at the wrong moment | While stones move, after the end's last stone, or with a no-tick choice open: a short note ("Wait until the stones stop"), and nothing is graded or recorded. If a request fails, the panel says so and names the key to press again |
| **M** or More / Fold | Folds the overlay to one bar: the AI's last call in one line, a line when coach cards are waiting, and the Hint and **Grade my call** buttons. It folds by itself at every new turn (untick *fold between turns* to keep it open) and opens when you ask for something (G, L, X); drills keep it open |
| **,** and **.**, A−/A+, or drag **↔** | Size the overlay (remembered between games). Cards scroll when they don't fit. (`[` and `]` are the game's own broom keys, so they no longer size it) |
| *(automatic)* stones moving | The overlay hides while any stone is moving, so you can watch the path into the house, and comes back once they've all stopped. M or O brings it back for that throw; untick *hide while stones move* to keep it up (remembered) |
| **O** | Hide/show the overlay (F1–F3 also work if you hold fn on a Mac keyboard) |

**Shots the AI knows:** draws, guards (centre and corner, plus **cover guards** on the line in front of one of
your stones in the house, tight or medium), freezes, come-arounds and draws behind any stone (hiding), taps and
raises, hits and rolls, peels, and doubles, triples, runbacks and raise takeouts, plus the finer plays:
**hit and roll behind cover** (the shooter hides where a straight takeout can't reach it on either turn),
**angle raises** to a named spot, **splits** (one of ours and the shooter both into the house) and **ticks**
(an opponent guard moved aside but left in play; never a centre-line guard before the 6th stone, the
no-tick rule). These are found by simulating a perfect throw at every broom position (1-inch steps at
control, normal and peel weight; ¾-inch steps around each candidate stone at draw and tap weight); the call
is the middle of the broom window that makes it, and the window's width shows how makeable it is. The call
read (L) names them too, e.g. "raise takeout: our Y4 onto B1" or "tick their B1 to the left", with the
window, whether a double is a small broom change away, and a warning when the rules would undo the shot. The hint panel also gives a **game plan**: offence (put stones in play)
or defence (take them out), from the AI's own numbers, with the main reason.

**Names:** a roll says where the shooter goes ("hit B1 and roll left" finishes left of B1 as the sheet is
shown). Backline+ is the heaviest tap; Hack and Hack+ are read and graded as hits. A tap back counts as
made when their stone ends a foot or more further back, or out of play. A hit on one of your own stones
says so ("clear our guard Y3", "hit our own Y3 and stay").

**Reading the cards:** *Win* is your chance to win the game after the call. Above 90% it switches to
*loss risk* with a decimal (and below 10% to win chance with a decimal), so calls stay distinguishable
when the game is lopsided. *End goal* is how often the end finishes the way the scoreboard wants
(named at the top, e.g. "score 2+ or blank", "force them to 1 or steal", "no steal of 2+"), and
*averages* is the expected points this end. Calls within 0.5% win chance are level; among level calls
the AI (and the #1 card) takes one that is clearly easier to make (10+ points), the way strong teams
play the percentages.

**How the AI decides (since 2026-12-13):** for each candidate call it simulates throws at its team's
skill, then keeps the best few (successive halving: 4, 16, 48, then 128 throws). On the way to the last
round, each of the 3 finalists is tried with the other 8 miss sides; one is used only if it wins again on
fresh throws by more than twice its own noise. On stone 15, the finalists' values also include the
other team's exact last-stone answer, which keeps the win chance shown honest (the value model ran
about 1.7 points high there). A per-decision test (`docs/REFINEMENTS.md`) settled these: the miss side
adds 1.5% win chance a game; the reply search on stones 13–14 picked no better calls, and putting an
equally good but easier call first (the near-tie rule of 2026-12-12) cost 2.3% a game, so both are off.
The AI's stone is always thrown: if a search fails it tries once more with 2 seconds, then throws a
plain call marked as a fallback in the banner.

**Sweeping:** in this game, sweeping is on/off per team and applies to all of that team's moving
stones. It cuts friction (the stone goes farther) and cuts curl (the stone goes straighter); there
is no directional (one-side) sweeping. The AI sweeps its own stones using only the game's noisy
sweeper calls, for weight only for now.

When the AI breaks the **no-tick rule** against you (the game itself only enforces the 5-rock
rule), the overlay asks whether to remove its stone and restore, or leave everything.

## How it works

- `bridge/` C# plugin (loaded by a 2-line Mono.Cecil patch of the copy, native on Apple
  Silicon): exports state, throws the AI's stones through the game's own controls (so the game
  applies its own error model), sweeps them using only the game's noisy sweeper calls,
  enforces no-tick, and draws the overlay. Talks to the engine over localhost TCP.
- `engine/` Python:
  - `physics.py`: numba replica of the game's physics, ported from the decompiled code. Free
    flight is exact; PhysX collisions are matched by an impulse model that uses the game's own
    material values. See `docs/CALIBRATION.md`.
  - `noise.py`, `rules.py`, `wp.py`: the game's error model, rules (+ no-tick) and win
    probability by end, score and hammer, built from the start-of-end model for the two teams'
    own skills and the ice (a hand-set table only when there are no models).
  - `shots.py`: the call library (draws, guards, freezes, come-arounds, taps, raises, hits and
    rolls, peels, throw-aways).
  - `search.py`: noise-aware search over calls (value models after each throw, exact scoring after the
    last stone), with the miss side and the reply lookahead on stone 15.
  - `match.py`: full games in the replica between engine settings, for strength checks and to check
    that the win chances the coach shows are calibrated (`docs/HEADTOHEAD.md`).
  - `ablation.py`: the per-decision test of the refinements (miss side, reply lookahead, near-tie
    rule): every decision searched with each one on and off, the calls rescored on new throws
    (`docs/REFINEMENTS.md`).
  - `server.py`, `coach.py`, `feedback.py`: plays the game and generates the coach text.
  - `summary.py`: the game summary, from the game log (your own calls against the AI's cards, broom and
    weight habits, Undo counts, rules).
- `docs/SPEC.md`: everything the engine relies on, traced to the decompiled game.

## Status

| Milestone | State |
|---|---|
| M0 decompile + spec | done (`docs/SPEC.md`) |
| M1 patcher + bridge | done; full AI-vs-AI games complete headless in about 3 minutes at 50× speed |
| M2 physics replica + rules + calibration | done; see `docs/CALIBRATION.md` |
| M3 engine v1, playable AI | done; beat the built-in heuristic policy 13–7 in a test game |
| M4 in-game coach (hint, quiz, broom/weight feedback, no-tick prompt) | done, visually checked |
| M5 learned evaluation | round 2 installed 2026-12-10 02:36: 16 models, 1.28M positions on FASRC, with the finer plays (rolls to cover, raises to a spot, splits, ticks) in the candidate set. Fit matches round 1 (win-probability error within ±0.001 at every stage); top call unchanged on 19 of 24 classics, and the changes include corner guards with hammer and centre guards without (`data/strategy_r2_models.json`). Round 1 (2026-12-09 evening, after the sweep fix; lower error than the first set at 14 of 16 stages) is kept in `data/m5_models_new`, the first set (trained under the sweep bug) in `data/models_prev_*`. Head-to-head (2026-12-12, 16 pairs): beats v1 by +2.2 points a game (62% of games); self-play win chances calibrated (`docs/HEADTOHEAD.md`) |
| M6 post-game review, drills, outcome clouds, skill matching | done: `engine/review.py`, `Drills.command`, X in the game, `dashboard/skill-match.html`; game summary with rules for your next game (`engine/summary.py`, `Game Summary.command`, 2026-12-29) |

## Training the learned evaluation on FASRC (M5)

1. In a terminal, `ssh fasrc` (password + 2FA once; the connection is reused for about 8 h).
2. `N_TASKS=80 bash cluster/deploy.sh`: syncs the engine, builds the cluster Python env the first
   time, moves the previous models and data aside, and submits the backward-induction chain (shot 15
   down to 0: 80 data jobs of 1,000 positions, then a training job, per shot; ~2 h).
3. `bash cluster/status.sh` shows the queue and each model's validation error.
4. `bash cluster/wait_and_fetch.sh` waits for the last model and downloads all 16 into
   `data/m5_models_new/`; check them (`tools/strategy_check.py data/m5_models_new`), then copy them
   into `models/`. The engine loads `models/` when it starts; without them it uses the v1 rollouts.

Tests: `.venv/bin/python -m pytest -q tests`. Game logs (every message) go to `data/games/`.

End-to-end checks against a test copy of the game (headless, your game and its settings untouched);
`bash build/test/build_test_app.sh` rebuilds the copy from the current sources:

```bash
T="build/test/Chess On Ice AI Test.app"
.venv/bin/python tools/bridge_retake_check.py "$T"    # retakes, reconnects, no-tick (1.5 min)
.venv/bin/python tools/e2e_smoke.py "$T"              # one end of the real engine (2.5 min)
.venv/bin/python tools/drill_smoke.py "$T"            # a drill session (30 s)
.venv/bin/python tools/worker_orphan_check.py         # search workers exit with the engine (no game)
```

The folder can be moved or renamed: the launchers, the build scripts and the Python environment
(`.venv`) find their own location. Move `.venv` with it (some copy tools skip it); without it, make a
new one with `python3 -m venv --system-site-packages .venv` and
`.venv/bin/python -m pip install -r requirements.txt`.

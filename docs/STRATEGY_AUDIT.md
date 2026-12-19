# Strategy audit: the AI vs. how elite teams play (2026-12-10)

Models: round 2 (installed 2026-12-10 02:36). **Updated the same evening: the win-chance table now
comes from the models (§2.1)**; numbers are with the new table unless marked "old table".

Skill levels are the game's presets for both teams: **Expert** (index 2: 7 of 8 throws within ±2 in of the broom and ±2 ft on draw weight) and **Advanced**
(index 3: ±3 in, ±3 ft) are the two closest to real elite execution; **your level** is Beginner-
Intermediate (index 6), the setting of your latest game. Real-world numbers are from DoubleTakeout
(Grand Slam shot logs 2020–25 and its win-probability model for top-25 teams, 5-rock era) and the
coaching sources listed at the end. Scripts for every number are listed at the end.

## Summary

- **Matches elite play** on first stones, end plans by score, blank vs. one when tied late, and the
  last end. Where the AI's first stone differs from what most elite teams throw, it's within 1 point.
- **Biggest lapse, fixed 2026-12-10**: what a single, a blank and the hammer are worth came from a
  hand-set table that treated every end alike whatever the score and averaged both teams' skill. It
  now comes from the AI's own start-of-end model for each team's skill, the ice and the score. At
  Expert the new values land on real elite win chances (up 2 without hammer with two ends left: 92%,
  real 89–92%, old table 83%).
- **At your level (Beginner-Intermediate)** the game is far more volatile: 44% of ends are stolen,
  blanks almost never happen, and the hammer is worth about 4 points of win chance in a tied game. The
  coach's end goals now say so: with hammer "score or blank (no steal)" instead of "score 2+ or blank",
  without hammer "steal" instead of "force them to 1". The AI's shot choices barely change (2 of 24
  classics and 2 of 48 positions from your games, each worth under 0.1 pt), because at this level the
  best shot usually wins on every outcome. The one real change: last stone with hammer and an empty
  house, it now takes the single instead of blanking (worth 2–6 pts in ends 2–7).
- **Smaller lapses**: coin-flip picks among near-ties, no miss-side choice, one-shot lookahead (all three
  fixed 2026-12-12, §2.2–2.4), training positions from a simple policy, nets trained on the old table's
  values.
- **Where it overrules the textbook** (hit instead of guarding your shot stone, etc.), deeper search and
  a less precise skill both back the AI, in this game's physics.
- **Skill settings**: Advanced gives the scoring pattern closest to real elite curling; your setting
  plays like club curling, and the AI now plans for that.

## 1. Where it plays like elite teams

What elite teams do is from the Grand Slam logs (% of first stones, men / women).

| Situation | Elite teams | AI |
|---|---|---|
| No hammer, first stone, tied | guard 75–100% | centre guard |
| No hammer, first stone, last end, up 1 | guard 76% / 82% | Advanced: centre guard. Expert: draw |
| No hammer, first stone, 2 ends left, up 2 | men guard 84%, women draw 58% | draw (old table: Expert guarded) |
| Must steal, last end | guard | stacks centre guards |
| Hammer, first stone, tied early (usually facing a guard) | draw 61% / 59% (guard 24% / 16%) | draw to the four-foot |
| Hammer, first stone, tied, last end | draw 81% / 76% | Advanced: corner guard (tap-back 0.2 pt behind). Expert: taps the centre guard back |
| Hammer, first stone, down 1 in the last end or down 2 | guard 72–91% | corner guard (Expert down 2: centre or corner guard; old table: hit) |
| Hammer, up late, centre guard protected by 5-rock + no-tick | clear it legally | taps it back into the house |
| Tied with hammer, two ends left, nothing to score | blank (worth +19 to +28 pts in the model) | Expert: hits and rolls out, 3 pts better than drawing for one. Advanced: draws for one (level, 0.6 pt) |
| Last end, up 1 without hammer, they have two in and a guard | keep it clean | peels the guard |
| Last stone, tied, last end, they're sitting shot | hit for the win | soft hit / hit and roll that wins 98% |
| Up 2 with hammer, last end, guards in front | remove guards | runback on the guards |

## 2. Lapses, most important first

### 2.1 What a single, a blank and the hammer are worth (fixed 2026-12-10)

Every call is scored by the win chance each end result leads to. Those values came from a hand-set table
in `engine/wp.py` that assumed **one end-score pattern for every end, whatever the score**, and averaged
both teams' skill. They now come from the AI's own start-of-end model (`NetWinProb`): working back from
the last end, each end's results are valued by the later ends, and the model gives how that end goes
when both teams play their best for that score, each at its own skill. The hand-set table is only the
fallback when there are no models.

| Hammer team's end results, first end, tied | 2+ | 1 | blank | stolen |
|---|---|---|---|---|
| Real elite, Grand Slams 2020–25, men / women | 33% / 33% | 34% / 34% | 14% / 9% | 19% / 23% |
| Old table (elite setting) | 37% | 30% | 16% | 17% |
| The game at Expert | 26% | 38% | 24% | 12% |
| The game at Advanced | 31% | 34% | 14% | 21% |
| The game at your level | 29% | 26% | 1% | 44% |

| Win chance or value | Real elite, men / women | Old table (elite) | New: Expert | New: Advanced | New: your level |
|---|---|---|---|---|---|
| Last end, tied, with hammer | 89% / 80% | 79% | 86% | 80% | 58% |
| Last end, up 1, without hammer | 61% / 61% | 55% | 63% | 59% | 59% |
| 2 ends left, up 2, without hammer | 92% / 89% | 83% | 92% | 88% | 76% |
| Second-last end, tied, with hammer: blank minus take one | +28 / +19 pts | +24 | +23 | +21 | −0.5 |
| Mid-game, tied, with hammer: blank minus take one | +4 to +9 / 0 to +7 pts | +8 | +6 | +5 | −4 |

What changed:
- **At Expert the new values match real elite curling** on all five rows, with nothing tuned to real
  data; the old table was too pessimistic about late leads (83% vs. 89–92%).
- **End plans follow the score.** With hammer and leading from mid-game on, the coach's end goal is now
  "score or blank (no steal)" rather than "score 2+ or blank" (a leader takes the single); without
  hammer and trailing it's "steal" rather than "force them to 1" (a forced single only extends their
  lead).
- **At your level** the hammer is worth only about 4 points in a tied game (52% vs. 48%), because 44% of
  ends are stolen. So with hammer any score is good ("score or blank (no steal)"), and without hammer a
  forced single is no longer a good result: it gives up a point for a hammer that's worth little
  ("steal"). The old table said "score 2+ or blank" and "force them to 1 or steal".
- **Calls**: the top call changed in 2 of 24 classics at your level (each a draw for a nearly identical
  draw), 1 at Advanced (c17, blank or take one: now draws for one, level with the hit and roll within
  0.6 pt) and 7 at Expert, mostly swaps among near-equal calls; c06 (down 2 with hammer in end 7) now
  guards, as the textbook and elite teams do. Win chances in the coach move by up to ~10 points in
  close late-game spots.
- **Why so few calls change at your level** (checked on 48 positions from your games): the call changed
  in 2, and the old call was at most 0.05 pt worse under the new table. Three reasons:
  - About 97% of the change in what each end result is worth (mid-game) is a uniform shift and stretch,
    which moves every option's win chance together.
  - The new values weigh a steal more heavily than a 2 (mid-game, tied, with hammer: a single beats
    being stolen on by 15 pts and a 2 beats a single by 10; the old table had 8 and 14). But at this
    level the same shot does both jobs. In 28 of the 48 positions the top three options were the same
    type of shot. In 19 of the other 20, the AI's pick was at least as good on every outcome as the best
    option of another type, and then no change in values can flip it.
  - The nets' forecast of the rest of the end barely moves: 1.4% of the predicted odds shift with the new
    values, against 10.5% for a "need 3 in the last end" situation.
- **The one real change at your level**: last stone with hammer and an empty house, ends 2–7. The old
  table blanked (a guard short of the house) to keep the hammer; the new one draws for the single,
  worth 2–6 pts (0.4 when tied in end 7). It rarely comes up, because at this level the house is almost
  never empty before the last stone.

Remaining limit: the nets learned with the old table's values as their game-situation input, so with the
new values they extrapolate a little. The next training round should draw its situations from the new
table (`docs/NEXT_STEPS.md` item 7).

### 2.2 Near-ties decided by noise, and an odd tie-break (medium)

Very different plans are often within a fraction of a point of each other: hit vs. corner guard down 2
(0.2 pts); "tap back B1" at 15% make vs. hit and roll at 100% (0.2 pts); peel vs. tap back (0.1 pts).
The AI's own error is bigger than that (value nets 0.2–4 pts, sampling about 1 pt), so its pick among
them is a coin flip, and ties are broken by expected end score rather than by make % or risk. Elite
teams take the conventional or higher-percentage shot in those spots. Fix: within ~0.5 pt of the best,
prefer the higher make % and lower spread, and show such calls as equivalent in the coach.

Partly done (2026-12-11): the coach now marks win gaps under 0.5% as "level with #1" and shows each
card's end odds side by side (differences of 3+ points), so near-ties are compared on how the end goes.

Done (2026-12-12): among calls within 0.5 points of the best on the same throws, one that is 10+
points easier to make goes first, for the AI and the #1 hint card, with a note saying why. In a test
self-play game it applied on about a quarter of the decisions, mostly early in an end.

### 2.3 It never chooses the miss side (small, free)

Coaching material says "miss to the pro side"; elite teams call it every shot. Every AI call uses the
centre line tolerance and the game's default weight tolerance. Trying the 9 miss-side settings on its
chosen call adds 0–1.2 points in 8 classic positions (last stone tied: +1.2; blank attempt: +1.1). Fix:
score the miss-side variants of the finalists.

Done (2026-12-12): each finalist's 8 other settings are screened on the shared throws and the best is
used only if it wins again on fresh throws by more than twice its own noise. That noise is ~0.1 point
early in an end and ~1.5 points on the last stones, so without the second test a third of the
decisions in a test game changed miss side, many on noise. The cards and the AI's banner name the miss
side (light / heavy, wide / narrow).

### 2.4 One-shot lookahead (smaller than it looks)

Skips reason about the reply ("if we guard, they'll come around"). The AI scores one throw and lets a
value net judge the rest. Searching the opponent's best reply too agreed with the AI in all three
positions where it disagrees with the textbook (§3), and in "Guard your shot stone" it widened the
gap from 6 to 14 points. Worth adding for the last few stones of an end.

Done (2026-12-12) for stones 13–15, kept for stone 15 only since 2026-12-13 (on stones 13–14 it picked
no better calls; `docs/REFINEMENTS.md`): the finalists' one-shot values get the average correction from
searching the opponent's best reply on 12 of their 128 throws (the corrections vary much less than the
values, ~1–2 points from throw to throw). The fast reply search agrees with a full search within ~1
point. In the test positions the correction was −2 to −5 points on stone 15 (exact last-stone reply)
and up to +13 points on stone 14, where the model for the position before stone 15 undervalued a
centre guard.

### 2.5 How the nets were trained (medium, slow to fix)

Training positions come from a simple rule-based policy plus 35% random calls, not from strong play,
and each candidate in the training search gets only 6 simulated throws before the top 3 are re-checked.
Elite structures (stacked centre guards, corner come-arounds) are rarer in training than in real games,
so the nets are least reliable there (validation error up to ~4 points just before the last stone).
Fix: generate the next round's positions with the AI's own play, with more throws per candidate.

## 3. Where it overrules the textbook, and holds up under checking

Gap = AI's call minus the best textbook-style call, in win-chance points. "Two shots ahead" searches the
opponent's best reply in 24 outcomes of each call.

| Classic position | Textbook | AI's call | Gap, one shot ahead (Expert) | Gap, two shots ahead (old table) | Gap at Advanced |
|---|---|---|---|---|---|
| c23 Guard your shot stone (hammer, 3 stones left, tied mid-game) | tight centre guard | hit their side stone, roll out | +5.6 | +14.2 | +4.8 (two ahead, old table: +12.8) |
| c15 Raise for shot | raise your guard | double | +6.1 | not run | +4.7 |
| c12 Their shot stone is buried (no hammer) | freeze to it | hit the open stone and roll behind their guard | +2.7 | +3.7 | +2.8 |
| c24 Up 2 late, no hammer, they set guards | peel their guard | soft hit on their shot stone | +1.6 | not run | +3.0 |
| c21 Split the house (no hammer) | come around your guard | hit their shot stone and stay (Expert: a double, level) | +2.3 | +1.1 | +2.2 |
| c02, c06, c13, c19, c20 | corner guard, come-around, double, hit and hide | various | ≤ 0.5 (ties) | | ≤ 0.9 |

Why c23 goes against "guard your shot stone": after a perfect tight guard, the opponent's best reply
curls around it and taps the button stone back (96% make at Expert), and they hold the AI to one or
steal 66% of the time. After the hit, they have to take the shot stone out in the open, and the AI
still scores 2+ 46% of the time (34% after the guard). With 4½ ft of curl and elite precision, a guard
9 ft in front doesn't cover a button stone when only their stone and your hammer are left. The rule is
a good default; this is a spot where the numbers beat it. (For c02 the "corner guard" answer is the
older convention: elite hammer teams now draw 59–61% of the time there, as the AI does.)

## 4. Model differences to keep in mind

- **Skill presets**: "Professional" (±1 in, ±1 ft) is more accurate than real elite teams. The game at
  Expert blanks about a quarter of ends (real elite 9–14%); at Advanced its end results are closest to real elite.
  Errors are independent bell curves; real misses have tendencies (inside/outside, over-curling) and
  sweepers can fix line, which the game can't.
- **Extra end**: Chess On Ice plays one extra end and then calls a tie; in real curling a blank in an
  extra end means another extra end, so the AI values blanking the extra end at 50%, a real team at
  about 75–87%.
- **Ice** never changes, so the AI never has to read it.
- **Opponent**: assumed to play its best at its skill; the AI doesn't learn from how you're actually
  throwing (correct for the game, unlike real ice).
- **Not checked yet**: the AI's shot mix over whole games against elite shot mixes (draws 25–33%,
  take-outs 14–22%, hit and rolls 7–12%, doubles 5–8%, peels 5–8%, guards 5–9%); needs a full-game
  self-play harness (`docs/NEXT_STEPS.md` item 1).

## 5. Guards at your level (2026-12-13)

You felt the AI undervalues guards. At Beginner-Intermediate (6/6/6) it almost never guards: in
self-play its first stone without hammer was a guard in 0 of 150 tied ends (elite: 75–100%), and
with hammer never a corner guard. By its own numbers, though, guards are nearly level: 0.1 point
behind its draw to the top twelve-foot on stone 1, about 1 point behind with hammer on stone 2.

`tools/guard_check.py` throws each call and lets the AI play both sides on from there, on the same
random draws for every call (32–48 trajectories), then scores the position with the value model
(or exactly, at the end of the end). "Played on" is the gap after that, textbook call minus the
AI's call, in win-chance points:

| Spot | One-shot gap | Played on | Reading |
|---|---|---|---|
| Stone 1, no hammer, tied / tied late / up 1 late (centre guard) | −0.1 / −0.1 / −0.2 | −0.2 / −0.5 / −0.7 (±0.2–0.3) | draw holds |
| Stone 2, hammer, vs centre guard / top-house stone / down 2 (corner guard) | −0.9 / −1.0 / −1.2 | −0.6 / −0.9 / −1.0 (±0.3) | draw / tap holds |
| c03 build the centre (centre guard) | −0.6 | −1.0 ±0.5 | draw holds |
| c11 must steal (second centre guard) | −1.8 | −1.3 ±0.8 | draw holds |
| c20 come around your guard | −1.8 | −3.7 ±0.8 | tap-back holds |
| **c23 guard your shot stone (stone 14, played to the end, exact)** | **−3.5** | **+1.3 ±2.0** | **guard undervalued by 4.6 ±1.6** |

So opening guards are not undervalued at this level (draws miss so often, 16% for a four-foot draw,
that the follow-ups guards set up rarely come off); a guarded shot stone late in the end may be.

The call library had only guards on a fixed grid (centre or corner, at set lengths), so it couldn't
guard a particular stone, and the call reader (L) snapped a guard within a foot of the centre line to
"centre guard", sending your broom 8" off the line that covered your stone. Fixed 2026-12-13: cover
guards ("guard our Y3", tight and medium, on the stone's line from the hack) in the library and the
reader, made when they end up on that line.

Why the value model can miss this: it reads each stone on its own (position, team, house / guard
flags) and adds them up (`engine/valuenet.py`, DeepSets). Nothing in it sees pairs: which stone is
shot, which stone a guard covers, backing, freezes. The search simulates every throw, so the
shot in hand gets them right (a draw onto backing stops more often); what the model has to judge is
what such a structure is worth for the stones still to come. Fix (with §2.5's): pairwise features per
stone (shot / counting, covered by, backing, frozen to) or attention between stones, trained on the
AI's own positions.

## Sources

- DoubleTakeout win probability (top-25 teams, 5-rock era): https://doubletakeout.com/winprob/men/1-25
- DoubleTakeout Grand Slam shot logs (end results, first-stone choices; tabulated by a research agent
  from the public data): https://doubletakeout.com/shot_log_events
- Even-end theory (blank vs. take one, Slams): https://doubletakeout.com/blog/17-even-end-theory/
- Up 1 without vs. down 1 with hammer: https://doubletakeout.com/blog/13-down-1-with-or-up-1-without/
- Effect of the 5-rock rule: https://doubletakeout.com/blog/the-effect-of-the-5-rock-rule/
- USA Curling basic strategy (Level I): https://southshorecurling.com/wp-content/uploads/2013/03/USA_Curling-basic_curling_strategy.pdf
- Shot-type taxonomy and scoring: https://curlit.com/powerpoint/StatsTraining_2025_2026.pdf

Scripts (this session's scratchpad): `classic_dive.py`, `pro_probe.py` (textbook / first / tolerance),
`first_gap.py`, `two_ply.py`, `reply_c23.py`, `dist_check.py`, `dist_dp.py`, `wp_states.py`, `lenience.py`;
for the new table `wp_fix_check.py`, `goal_grid_wpfix.py`, `c17_check.py`, `nuance/` (`uvec.py`, `run_pass.py`,
`net_sens.py`, `summarize.py`: your-games check) and `tools/strategy_check.py` (outputs in
`data/strategy_table_{old,new}_{expert,beginint}.json`, `data/strategy_table_new_advanced.json`).

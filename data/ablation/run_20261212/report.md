# Per-decision test of the 2026-12-12 refinements (run_20261212)

The AI with all three refinements played itself in the physics replica (`engine/ablation.py`). At every decision the same position was also searched with the refinements off, and with each one switched on alone. Whenever that changed the call, every call picked was scored again on 1024 new throws, the same throws for each; on stones 13–15 the rescoring allows for the opponent's best reply, searched with 4× the throws of the live lookahead and a stronger reply search. Win chance for the team throwing, in percentage points; positive means the refinement helps.

Skill [6, 6, 6] for both teams, ice [18, 25, 34, 0]. 12 games, 1536 decisions (started 2026-12-12 13:29).

| Refinement | Calls it changed | Gain when it changed (95% range) | Per team per game (95% range) | Verdict |
|---|---|---|---|---|
| Miss side | 161 of 1536 (10%) | +0.22 (+0.18 to +0.27) | +1.5 (+1.1 to +1.9) | helps |
| Reply lookahead (stones 13–15) | 114 of 288 (40%) | +0.04 (-0.04 to +0.12) | +0.2 (-0.2 to +0.6) | too close to call |
| Near-tie rule | 360 of 1536 (23%) | -0.15 (-0.19 to -0.12) | -2.3 (-2.9 to -1.7) | costs |
| All three together | 491 of 1536 (32%) | -0.00 (-0.02 to +0.02) | -0.1 (-0.5 to +0.4) | too close to call |

Per team per game: the rescored gains summed over one team's decisions in a game, which is, to first order, how much the refinement changes that team's chance of winning the game. The ranges come from resampling whole games.

## What the search thought at the time

The search's own value of each change (what the coach's cards show), next to the rescoring, over the same changed calls. A search that picks the best of several noisy estimates is flattered by its own noise, so the rescoring is usually lower.

| Refinement | Search said, when it changed the call | Rescoring found |
|---|---|---|
| Miss side | +0.28 | +0.22 |
| Reply lookahead (stones 13–15) | +0.57 | +0.04 |
| Near-tie rule | -0.14 | -0.15 |

## By stone

Gain when it changed, in points of win chance (calls changed).

| Refinement | Stones 1–6 | Stones 7–12 | Stones 13–15 | Stone 16 |
|---|---|---|---|---|
| Miss side | +0.08 (43) | +0.15 (71) | +0.32 (39) | +1.20 (8) |
| Reply lookahead (stones 13–15) | – | – | +0.04 (114) | – |
| Near-tie rule | -0.08 (116) | -0.17 (159) | -0.21 (69) | -0.18 (16) |
| All three together | -0.05 (139) | -0.09 (192) | +0.12 (141) | +0.35 (19) |

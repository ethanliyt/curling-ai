# Head-to-head and calibration (run_20261212)

Full games in the physics replica (`engine/match.py`): **new** = the live AI when the run started (value models, miss side, reply lookahead on stones 13–15, near-tie rule), **models** = value models only (the AI before 2026-12-12), **v1** = rollouts and the hand-set win table. Pairs are played on the same throws with colours swapped.

Skill [6, 6, 6] for both teams, ice [18, 25, 34, 0], 8.0 s per decision. 132 games so far (started 2026-12-12 03:45).

## Strength

| Match | Games (pairs) | Score of the first engine (95% range) | Elo | Points per game (95% range) |
|---|---|---|---|---|
| new vs v1 | 32 (16) | 62% (44–81%) | +89 | +2.16 (+0.5 to +3.8) |
| new vs models | 60 (30) | 53% (40–67%) | +23 | +0.82 (-0.8 to +2.5) |

A score range above 50%, or a points range above 0, means the first engine is stronger with about 95% confidence. Points per game is the more sensitive of the two: a 1-point edge does not always change who wins.

## Calibration: self-play (new vs new)

Each decision's predicted win chance for the team throwing, against whether that team won. These are the numbers the coach shows.

5200 decisions in 40 games. Brier score 0.182 (a coin flip: 0.250); average predicted 50.1%, won 50.0%.

| Predicted win chance | Decisions | Average predicted | Actually won (95% range) |
|---|---|---|---|
| 0–10% | 483 | 4% | 3% (0–11%) |
| 10–20% | 316 | 15% | 14% (5–26%) |
| 20–30% | 349 | 26% | 26% (13–39%) |
| 30–40% | 454 | 35% | 39% (27–50%) |
| 40–50% | 990 | 46% | 48% (42–54%) |
| 50–60% | 1004 | 55% | 52% (46–57%) |
| 60–70% | 444 | 65% | 60% (48–72%) |
| 70–80% | 355 | 75% | 77% (63–88%) |
| 80–90% | 319 | 85% | 85% (73–95%) |
| 90–100% | 486 | 96% | 97% (89–100%) |

## Each engine's own numbers in new vs models games

Brier score: new 0.155 on 3880 decisions, models 0.154 on 3880 decisions, in 60 games. Each engine predicts as if its opponent played like itself, so a stronger engine wins more often than it predicts and a weaker one less.

| Predicted win chance | new: decisions | new: predicted → won (95% range) | models: decisions | models: predicted → won (95% range) |
|---|---|---|---|---|
| 0–10% | 481 | 3% → 4% (0–10%) | 480 | 3% → 1% (0–4%) |
| 10–20% | 267 | 15% → 15% (4–30%) | 199 | 15% → 5% (0–14%) |
| 20–30% | 337 | 25% → 32% (15–50%) | 293 | 26% → 14% (3–29%) |
| 30–40% | 354 | 36% → 34% (20–53%) | 356 | 35% → 22% (8–38%) |
| 40–50% | 555 | 46% → 44% (30–60%) | 559 | 46% → 41% (27–55%) |
| 50–60% | 550 | 54% → 58% (44–73%) | 546 | 54% → 57% (40–70%) |
| 60–70% | 347 | 65% → 78% (62–91%) | 352 | 64% → 65% (46–80%) |
| 70–80% | 311 | 74% → 87% (74–97%) | 337 | 75% → 69% (51–85%) |
| 80–90% | 185 | 86% → 95% (86–100%) | 271 | 85% → 84% (68–96%) |
| 90–100% | 493 | 97% → 99% (96–100%) | 487 | 97% → 96% (90–100%) |

Ranges: strength from the pairs (t interval), calibration from resampling whole games, since the decisions within one game are not independent.

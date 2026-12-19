# Physics and noise validation (M2)

All comparisons are against the real game, run headless through the bridge. Each logged shot
carries the game's own record of the thrown broom x and distance, and the final position of all
16 stones, so any shot can be replayed exactly with the replica (`engine/replay.py`).

## Free flight (no collisions): exact port

| Check | Result |
|---|---|
| Friction constant k (curl 4.5 ft, 14.5 s hog-hog, 3.0 s split) | replica 0.4305831, game 0.430583179 |
| 53 logged shots with no contact | median error 0.0018 ft, max 0.0038 ft (0.05 in) |

The remaining ~0.002 ft is float32 (Unity) vs float64 (replica) arithmetic over ~2,700 steps.

## Collisions (PhysX)

The replica's impulse model uses the game's own material values (Granite3D: restitution 0.97,
friction 0.15, average combine; contact offset 0.01 per shape, so 0.02 ft per pair; bounce
threshold 0.002), PhysX-style speculative contacts, sphere inertia with spin transfer, and the
game's post-hit speed cut. A grid search confirmed the material values are the best fit
(`tools/m2_calibrate.py`).

The key finding: `Rock.OnCollisionEnter` cuts the struck stone's speed by 5/24 ft/s, but Unity
fires that callback when PhysX first *generates* the contact. When stones come within the 0.02 ft
contact distance one step before the impulse, the struck stone is still at rest, so the cut does
nothing. Modelling this took struck-stone travel from a 0.85 median ratio to 1.000
(IQR 0.998–1.007).

| Shots (255 logged) | Median error | Within 3 in |
|---|---|---|
| Single hits (92) | 0.006 ft | 87% |
| Multi-stone shots (107) | 0.023 ft | 85% |

The other ~13% are the same mechanism landing on the other branch. Whether the cut applies
depends on which 10 ms step a contact begins in, which flips on sub-millimetre differences (the
float32 residual above). Under real execution error (inches), Monte Carlo samples fall on each
branch at the game's own rate, which is what matters for make rates (below).

## Execution error model

Across 402 logged throws at skill 4 (residuals standardised by the model's σ = setting / 1.5,
tolerance shifts removed):

| Error | Standardised sd (expect 1 ± 0.035) | Mean (expect 0 ± 0.05) |
|---|---|---|
| Line | 1.003 | +0.028 |
| Draw distance | 1.013 | +0.015 |

## Make rates under noise (whole pipeline)

`tools/m2_makerate.py` fixes a position in the game, throws the same engine-generated call
hundreds of times (Undo between throws, AI sweeping active), and compares the game's make rate
with the replica's Monte Carlo estimate (3,000 samples) from the identical position.

Skill 4 for both teams, position fixed at shot 4, 200 game throws per call:

| Call | Game make rate (95% CI) | Replica | Difference |
|---|---|---|---|
| Hit and stay (control weight) | 66.0% ± 6.6 | 69.8% | +3.8 |
| Draw to the button (AI sweeping on) | 62.5% ± 6.7 | 61.8% | −0.7 |
| Freeze to an opponent stone | 33.0% ± 6.5 | 33.9% | +0.9 |

All three replica estimates fall inside the game's 95% interval. The draw includes the AI's
sweeping on the game's noisy sweeper calls, so that model is validated too. With 200 throws per
call the test resolves about ±6.6 points. Confirming the plan's ±2-point bar needs about 1,500
throws per call: rerun `tools/m2_makerate.py --trials 1500` (about 1 hour, mostly because the
game's Undo re-renders stone paths).

## Sweep controller fix (2026-12-09)

The sweepers' read on the weight (the game's `goLaserWeight`) refreshes only every 3 s. The
old controller (bridge and replica alike) swept whenever the last read was short, so a draw
1 ft light got a 3-second block of sweeping right after the hog line, worth 2-3 ft at that
speed, and overshot. The replica matched the game, so the AI "knew" its draws failed:

| call (skill 2/1/1/1) | old make % | old depth error | new make % | new depth error |
|---|---|---|---|---|
| draws in the house | 8-22% | -2.0 to -2.7 ft | 93-95% | -0.2 ft |
| medium centre guard | 30% | -2.5 ft | 99% | -0.2 ft |
| tight centre guard | 57% | -1.9 ft | 99% | -0.2 ft |

At skill 4/3/3/3: draws 11-16% -> 61-64%, guards 33-37% -> 75-77%.

New rule (Bridge.StepSweep and physics.simulate): still only the sweepers' read, but between
reads the controller dead-reckons its own effect. From the speed v the last read implies
(stopping distance 0.4 v^2.5 / k), sweeping moves the expected stop on by (1 - m) v per second
(m = the team's sweep multiplier). A fresh read is a blend of the original call and the truth,
so the share f = remaining/total of the controller's own gain that it misses is added back.
The engine sends k and m with each AI throw and in a `sweep_model` message.

Game vs replica after the fix (test copy of the app, 120 throws each, skill 4):

| call | game | replica |
|---|---|---|
| draw to the button | 0.783 ± 0.074 | 0.745 |
| tight corner guard (left) | 0.717 ± 0.081 | 0.726 |
| freeze to their Y2 | 0.242 ± 0.077 | 0.271 |
| come around Y1 to the top twelve-foot | 0.600 ± 0.088 | 0.569 |

The value nets in `models/` were trained with the old controller (a world where draws and
guards mostly failed), so their view of later shots is too pessimistic about draws until they
are retrained with the fixed one.

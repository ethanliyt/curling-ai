# Chess On Ice 4.2 — engine/bridge specification

Everything below is traced to the decompiled `SSWScriptAssembly.dll`
(`tools/decompiled/*.cs`, ilspycmd 11.2) or to the Unity asset files
(`tools/inspect_assets.py`). File:line references point into `tools/decompiled/`.
Original DLL SHA-256: `fdd1e48bf831be1d7e1571f67570724603995a2cb2981090fc53b78bbc0edf39`.

**Live code vs dead code.** `DeliverStone.cs` and `Stone.cs` are leftovers (their
`Start_NOPE` / `FixedUpdate_NOPE` are never called; the `YellowStone`/`BlueStone`
prefabs with mass 20 are unused). The live classes are `GameController`, `Game`,
`Rock`, `Physics`, `Shot`, `IceSettings`, `TeamsSkills`, `Randomness`, `ToggleSweep`,
`ButtonHandle`, `AdjustBroomPosition`, `ImportScenario`, `KeyboardInputs`.

## 1. Units, axes, geometry

- Units: **feet, seconds, slugs** (mass 1.3841 slug ≈ 20.2 kg).
- Origin = **far button**. +y points back toward the thrower. Far tee line y=0, far hog
  y=21, near hog y=93, near tee y=114, near back line y=120, hack y=126 (Rock.cs:92-96).
  Far back line y=−6. The thrower's hack-to-broom line passes through (0,126).
- x: lateral. Scenario-import text: "x is left if negative or right if positive".
- Stones sit at z = −0.17 (surface below at z=0, "up" is −z). **Distances to the pin use the
  3-D position**, i.e. `sqrt(x²+y²+0.17²)` (Rock.cs:606-613). Replicate this exactly.
- Stone radius 0.46 ft (sphere collider radius 0.5 × scale 0.92). House radius 6 ft →
  "in house" ⇔ pin distance < 6.46 (Rock.cs:601-604); scoring uses ≤ 6.46 (Game.cs:435).
- Sheet bounds while moving: removed if |x| > 6.54 or y < −6.46 (Rock.cs:311-318).
- In play ⇔ y ≤ 120 ∧ |x| < 6.54 ∧ y > −6.46 (Rock.cs:550-557).
- Guard ⇔ y ≤ 93 ∧ |x| < 6.54 ∧ y > 0.46 ∧ not in house (Rock.cs:592-599).
- Storage ("boards"): x = −6.5 + 13·team, y = −17.5 + 0.93·number (Rock.cs:855-863).

## 2. Time stepping and update order

- `Time.fixedDeltaTime = 0.01` set in `GameController.Start` (project default 0.02 is
  overridden). Fast-forward changes `Time.timeScale` (2–50×) only; physics unchanged.
- Per fixed step (Unity): all `FixedUpdate()` (each `Rock`, `GameController`) → PhysX step
  (detect contacts at start-of-step positions, integrate forces into velocity, solve
  contacts, integrate positions) → `OnCollisionEnter` callbacks.
- `Rock.FixedUpdate` order (Rock.cs:272-294), only while speed > 0:
  1. `lastSavedSpeed = speed`
  2. `ApplyHandleAtRelease` (once, when y ≤ 99): ω += rotation·Wi (VelocityChange)
  3. `RemoveIfPassingOutOfBounds` (|x|>6.54 or y<−6.46 → stop + storage)
  4. `StopIfAlmostStopped`: speed < 5/24 → v=ω=0, shot complete, hog check, bounds check
  5. `UpdateForces`, 6. `UpdateTorque` (forces accumulate for the coming PhysX step)

## 3. Physics model (Physics.cs, Rock.cs)

Constants: m = 1.3841, D_2H = 72 (hog–hog), D_2T = 93 (near hog → far tee),
ROTATIONS = 3.663.

**Ice calibration** (`Initialize_k`, from the hog-to-hog time T_2H of a T-line draw):
- Tf_T = T_2H / (1 − (21/93)^0.6) (time from near hog to rest for a T-line draw)
- Vi_T = (5/3)·93 / Tf_T (hog-line speed of a T-line draw)
- **k = (2/3)·Vi_T^1.5 / Tf_T**; kT_speed = 0.02771·k; kT_omega = 0.01317·k (unused)
- Closed forms under deceleration k/√v: Df(v) = 0.4·v^2.5/k, Vi(D) = (2.5·k·D)^0.4,
  Tf(D) = (2.0576131·D³/k²)^0.2.

**Delivery** (`Rock.Deliver` → `ApplyDirectionAndVelocity`, Rock.cs:1025-1060):
- Input: thrown broom x `bx` (already projected to y=0 and including line error),
  thrown distance `D` (feet travelled past the near hog under friction, incl. weight error),
  handle rotation (0,0,±1).
- Start position (bx·6/126, 120). Direction: toward (bx, 0), i.e. along the hack line.
- Thrower phase acceleration a = (D_split − Vi_T·T_split)/(−0.5·T_split²) with
  D_split = 27 (backline-to-hog) or 21 (T-line-to-hog), T_split from ice settings.
  (Typically negative: the stone decelerates between release and hog.)
- Release speed v0 = sqrt(Vi(D)² − 2·a·27) × **1.000928** (factor only if D < 1000).
- While y > 93: force = m·a along velocity, **no friction, no curl** (Rock.cs:771-778).

**Spin**: at y ≤ 99 ω += (0,0,±1)·Wi with **Wi = (5/3)·3.663·2π / Tf(99)** (independent of D).
CW = (0,0,−1), CCW = (0,0,+1) (ButtonHandle.cs). While moving, torque
−ω̂·0.02771·k/√v (ForceMode.Force); inertia I = (2/5)·m·0.46² = 0.11715 (sphere).
⇒ dω/dt = −(0.02771/I)·k/√v = −0.2365·k/√v. Since dv/dt = −k/√v as well, ω falls linearly
with speed (Δω = 0.2365·Δv) and is tuned to reach ≈0 when a T-line draw stops. When |ω| is tiny the fixed-magnitude torque flips ω̂ each step
(chatter) — replicate the discrete update.

**Friction + curl phase** (y ≤ 93):
- Sweep multiplier s = 86/(86 + S) while that team is sweeping, else 1 (GameController.cs:1463).
- Friction force magnitude m·k/√v · s, opposite velocity.
- Curl force magnitude **6.841289·(m/20)·k / v^1.25 · (curl_ft/4.5) · s⁴**, direction
  cross(ω̂, v̂) (Unity cross product). Zero if ω = 0 exactly. With CCW and v̂≈(0,−1,0) the
  curl pushes toward **+x**. `PlaceBroomOnTLine` puts the default broom at x = −curl_ft with
  CCW, i.e. a T-line draw curls exactly curl_ft back to the centre.
- Drift settings and hack side do not affect physics.

**Rest and removal**:
- Stop when speed < 5/24 ft/s (checked at start of step). On stop: if y ≥ 20.42 and the stone
  never touched another stone in play → hogged (storage) (Rock.cs:653-659).
- `boolHitAnotherRockInPlay` is set on *both* stones of any collision.

**Collisions** (PhysX, assets): sphere colliders r=0.46, material Granite3D friction 0.15
(static = dynamic), bounciness 0.97, both combine modes Average; rigidbody drag 0, angular
drag 0, gravity off, constraint FreezePositionZ only; PhysicsManager bounce threshold 0.002,
solver iterations 6 / velocity iterations 1, contact offset 0.01, sleep threshold 0.005,
discrete collision detection.
`Rock.OnCollisionEnter` (Rock.cs:1125-1162): if *this* rock was moving before the step,
the *other* rock's speed is reduced by 5/24 ft/s (to 0 if slower).

## 4. Weights (GameController.cs:148-155, 1277-1444)

`Df[41]` = 70, 72, 74, 76, 78, 80, 82, 84, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97,
98, 99, 102, 105, 107.83, 111, 118, 131, 141.1, 153.33, 167.87, 185.25, 206.25, 232, 263.5,
302.75, 352.5, 417, 501, 613, 770 (feet past the near hog).
Names (index): 0 "(0−) hogged", 1 hog line, 2 just over, 3 long guard, … 15 T-line draw
(93 ft), 21 back-line draw/takeout (99 ft), 22 Takeout Backline+, 23 Hack, 24 Hack+,
25 Board, 26 Board+, 27 Control−, 28 Control, 29 Control+, 30 Normal, 31 Normal+,
32–40 Peel 9 s … 5 s. `isDrawOrGuard` ⇔ index ≤ 20.
Sweeper-call text thresholds are in `SweeperCalls(d_f)`.

## 5. Execution error (GameController.cs:1113-1211, Randomness.cs, TeamsSkills.cs)

`Randomness.Gaussian(twoSigma, tol)` = z·(twoSigma/1.5) + 0.5·tol·twoSigma (Marsaglia
polar, `UnityEngine.Random`). So σ = setting/1.5 ("7 of 8 within" the setting) and a
tolerance of ±1 shifts the mean by ±0.75σ.

- **Line**: thrown bx = broom_x·126/(126 − broom_y) + Gaussian(line2σ, lineTol), where
  lineTol = DropdownLineTolerance.value − 1 ∈ {−1,0,+1}.
- **Weight** (`CalculateWeightWithError`): one draw g = Gaussian(1) (σ = 2/3), shift
  h = −0.5 (weight tolerance 0 "light"), 0 (1), +0.5 (2).
  a = Df[w] + draw2σ·(g+h); b = Df interpolated at index w + (takeout2σ/0.5)·(g+h)
  (clamped to [0,40]); **thrown D = whichever of a, b is farther from Df[w]**.
- Changing the weight auto-sets the weight tolerance: w ≤ 3 → 2 (heavy), ≤ 6 → 1,
  ≤ 20 → 0 (light), else 1 (`AdjustToleranceForWeightOf`).
- RNG order per delivery: line draw, then weight draw.

Skill tables (index 0 = perfect … 8 = worst; overall preset k sets all three to k−1):

| idx | line 2σ (ft) | draw weight 2σ (ft) | takeout weight 2σ (s) | sweeper strength (ft) |
|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 14 |
| 1 | 1/12 | 1 | 0.125 | 12 |
| 2 | 1/6 | 2 | 0.25 | 10 |
| 3 | 0.25 | 3 | 0.375 | 8 |
| 4 | 0.5 | 4 | 0.5 | 6 |
| 5 | 1 | 6 | 0.75 | 4 |
| 6 | 1.5 | 8 | 1 | 3 |
| 7 | 2 | 10 | 1.25 | 2 |
| 8 | 3 | 12 | 1.5 | 1 |

Sweeper weight-call error uses the thrower weight index (TeamsSkills.cs:83-91).

**Sweeper calls** (`UpdateWeightIndicator`, GameController.cs:315-345): at hog-to-stop
times 0, 3, 6, … s, estimate = true_stop + (noisy_called_stop − true_stop)·f, where
true_stop = y − Df(speed) (straight-line, from current speed), noisy_called_stop =
93 − CalculateWeightWithError(sweeper 2σ…) (based on the *called* weight index),
f = remaining-distance fraction (1 at the hog, → 0 near rest). Shown as the green
`goLaserWeight` line at y = estimate and as text. **This is the only information the AI's
sweeping may use.**

## 6. Game flow and rules (Game.cs, GameController.cs)

- `currentRockOutOf15` 0..15 within an end; hammer team throws odd indices.
  Team 0 = Yellow ("Team A"), team 1 = Blue ("Team B"); rock number = index/2.
- Loop: `PlaceRockInHack` (index++, rock to hack, controls active; AUTO/DEMO call
  `RandomThrow`) → user `DeliverRock` (gated by `cgButtonDeliverStone.interactable`) →
  when all stones stop: `FinishShot` (stop sweeping, `HandleFreeGuardZoneViolations`,
  `SaveShot`) → `PrepareNextRock` (`PlaceRockInHack` + `SetFreeGuards`) or `FinishEnd`
  (`ScoreEnd`) → Next End button (or auto after 5 s in AUTO/DEMO).
- **5-rock rule (R6)** — implemented exactly: `CurrentEndFreeGuardRuleActive` ⇔ index < 5.
  At each shot start, rocks #0 and #1 of each team that are guards get `isFreeGuard`.
  After the shot, if a free guard of the non-throwing team is out of play → all stones
  restored to the previous shot's final positions and the delivered stone goes to storage.
- **No-tick (R7) is not implemented** → bridge enforces it (see §8).
- Scoring: a team scores each stone with pin distance < opponent's closest and ≤ 6.46.
- Ends: 8 regulation ends; if tied after end 8, one extra end; after it the game ends
  even if tied (result 1–1 = tie). Scorer loses hammer; blank keeps it.
  First-end hammer: from scenario import, else random.
- Thinking clocks run while the rock is in the hack (not on the first rock of an end).

**Scenario import** (`ImportScenario.Save`): text after the keyword `Positions`, with
`A` and `B` sections of `(x,y)` pairs (`)(`→`;`). The team listed **second has the hammer**
(A first ⇒ Blue hammer). Entries without a comma → (0,−7) = out of play. At game start
(`StartGame2`) the stones are placed alternately (non-hammer #i, hammer #i, …) as if
thrown, each completing a shot — import only works at the start of end 1.
**Bug:** the B-list loop tests `array[j]` (A's list) instead of `array2[j]`, so B's stone j is
imported only if A's entry j is non-empty, and an A list shorter than B's throws
IndexOutOfRangeException (crashing `StartGame`). `Positions A;B` (Blue hammer) and
`Positions B;A;` (Yellow hammer) set the hammer with no stones safely; drills place stones with
the bridge's `place_stones` instead.

## 7. Control surface (for the bridge)

All members below are private unless noted → the bridge uses reflection.
- `GameController`: `game` (public), `rock` (public, current), `broom` (GameObject),
  `handle` (ButtonHandle), `weight` (Dropdown 0..40), `dropdownWeightTolerance`,
  `dropdownLineTolerance`, `sliderWeight`, `cgButtonDeliverStone`, `toggleSweep`,
  `goLaserWeight`, `teamsSkills` (public), `iceSettings` (public), `physics` (public),
  `AUTO`, `DEMO`, `DeliverRock()` (public), `RandomThrow()` (public), `PlaceRockManually`.
- `Game`: `rocks[2,8]` (public), `currentRockOutOf15`, `currentEnd`, `hammers[9]`,
  `scores[2,9]`, `totalScore[2]`, `shots[9,16]`; `CurrentRockTeam()`, `CurrentHammer()`,
  `SetFreeGuards()`, `ResaveRockPositionsAfterRepositioning()` (public).
- `Rock`: `X()`, `Y()`, `Speed()`, `IsInPlay()`, `IsFreeGuard()`, `IsMoving()`,
  `MoveToPosition()`, `PlaceInStorage()`, `EnableCollider()/DisableCollider()` (public).
- `TeamsSkills.teamsSkills[2,4]`, `IceSettings.iceSettings[4]` (curl = v/4 ft,
  hog-hog = 12 + 0.1·v s, split = 2 + 0.05·v s, split type 0 = backline-to-hog).

Quirks the bridge must respect:
1. **Setting the broom transform** makes `AdjustBroomPosition.Update` re-quantize x to
   0.1-inch dropdown steps and **reset the handle by side** (x ≤ 0 → CCW) on the next
   frame. Use x on the 1/120-ft grid and set broom → weight → tolerances → handle →
   `DeliverRock()` **in the same frame** (exactly what `RandomThrow` does).
   There are two `AdjustBroomPosition` instances (feet and fractions dropdowns) with their
   own pause flags, so a broom within ~2 ft of the centre line can also come back mirrored.
   A call that is written but not thrown in that frame (a loaded card, `show_call`, the
   AI's call on display, a retake) is therefore **held**: the bridge re-asserts broom and
   handle in `LateUpdate` for 6 frames (`HoldCall` / `HoldBroom`). In a model of the two
   instances (41,720 calls: every 0.1 in of broom, both handles, ten earlier brooms) 2
   frames are enough; with no hold the handle flips on every call whose handle is not its
   side's default and the broom moves on 1,272 of them, by up to 23.8 in. A click on the ice
   ends the hold.
2. **Setting the weight** resets the weight tolerance (§5) → set tolerance after weight.
3. `DeliverRock()` only acts while `cgButtonDeliverStone.interactable`; the bridge keeps it
   non-interactable during AI turns so Return can't throw the AI's stone.
4. Hotkeys used by the game: letters, digits, arrows, Space/Shift (sweep), Return
   (deliver), `\` (handle), `[` `]` (broom left/right), S/D/F (slow/pause/fast), Q
   (repositioning). The overlay uses G, L, X, M, O, R, J, comma and period (all free in the
   game), F1–F3 and the mouse. The bridge re-asserts the AI team's sweep state in
   `LateUpdate`.
5. The bridge must **never call `UnityEngine.Random`** (shared with the game's noise).
6. **Undo** (`Game.Undo`) restores weight, broom and handle but not the two tolerances, and
   quirk 1 then applies to what it restored. The bridge keeps each of your calls as
   delivered (per end and stone) and writes it back, held, when that stone returns to the hack.
7. **Undo after an end's last stone** lands on stone 16 again with the same end and stone
   number, so "the same stone is ready again after a delivery" is a retake as well. On a
   blank, `Game.RecordScore` leaves the end's score cells as they were, so the bridge zeroes
   the unfinished end's score (and the scoreboard texts) on every retake.
8. `NextEnd` and `StartGame` enable THROW at once while the sheet is still turning (the
   broom is hidden only then). `ButtonNextEnd` and THROW share a screen spot, so a
   double-click threw the first stone: delivery stays locked until the broom is back.
9. The sweepers' weight read (`UpdateWeightIndicator`, every 3 s) is computed from the
   live weight dropdown and weight tolerance. The bridge pins both at their delivery
   values while stones move.
10. `ToggleSweep` ignores a stop while that team's Shift key is held; for an AI team the
    bridge forces the stop (the fields `sweepYellow` / `sweepBlue`).
11. IMGUI clicks do not block `OnMouse*` raycasts or `DragSheet`. While the pointer is over
    the overlay the bridge pauses `DragSheet` every frame (the broom's and the sliders' own
    mouse-up un-pause it) and sets every camera's `eventMask` to 0; both are put back when
    the pointer leaves with the button up.
12. Overlay buttons run their action after the GUI pass they were pressed in (`AfterGui`):
    changing what is drawn between an event's Layout pass and the event itself throws
    `ArgumentException`.

## 8. Bridge hooks (Mono.Cecil patch of a private copy)

Injected static calls into `CurlingBridge.Hooks` (no Harmony, works on arm64 Mono):
- end of `GameController.Start()` → `OnGameControllerStart(GameController)` (creates the
  bridge MonoBehaviour);
- start of `Game.SaveShot(...)` → `BeforeSaveShot(Game)` (R7 check runs after the game's
  own R6 handling and before the shot record is saved);
- end of `GameController.PlaceRockInHack()` → `OnRockInHack(GameController)`.

R7 enforcement: before each delivery of shots 0–4 the bridge snapshots positions and the
set of opponent free guards touching the centre line (|x| ≤ 0.46 + ¼ in = 0.481 ft). In
`BeforeSaveShot`, if such a guard is still in play but no longer touches the centre line,
the non-offending team chooses: (a) restore the snapshot and send the delivered stone to
storage, or (b) leave all stones. If it went out of play, R6 has already handled it.
A retake drops an unanswered choice, the snapshot is taken again after a restore, and an
unanswered `r7_violation` is sent again when the engine reconnects.

Messages (JSON lines over localhost TCP, port 47321 or `CURLING_BRIDGE_PORT`): the bridge
sends `hello`, `state` (reason `rock_in_hack` with `retake: true` when the stone was taken
back, `request`, `connected`, `drill_ready`, `undone`, `stones_placed`, `r7_restored`,
`r7_left`), `turn`, `delivered`, `shot_result`, `end_result`, `game_over`, `ui`, `applied`,
`intent`, `r7_violation`, `clicked`, `error`. After a retake of an end's last stone the
`delivered`, `shot_result` and `end_result` of that stone are sent again and replace the
earlier ones. While the engine is disconnected the bridge keeps up to 400 of the messages
that record the game (turn states, `delivered`, `shot_result`, `end_result`, `game_over`,
no-tick states) and sends them, marked `"replayed": true`, right after `hello` on reconnect
and before the current `state`. A `play` for a turn that has gone is answered with an
`error` starting "stale". `screenshot` only writes `.png` files; `overlay_click` (hint,
lock_call, r7_restore, r7_leave) presses an overlay button for the checks in `tools/`.

## 9. Open items (verified empirically in M1/M2)

- Exact PhysX contact response under discrete detection (penetration-dependent normals)
  → fit the replica's collision model against game data.
- Which handle is "in-turn" for a right-hander in on-screen terms (CW curls toward −x).
- The 1.000928 release factor compensates integration error; confirm draws land on Df.

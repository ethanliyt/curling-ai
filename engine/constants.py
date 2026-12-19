"""Game constants for Chess On Ice 4.2, transcribed from the decompiled code.

See docs/SPEC.md for the source of every number. Units: feet, seconds, slugs.
Origin at the far button; +y points back toward the thrower.
"""
from __future__ import annotations

# --- geometry ------------------------------------------------------------------------
ROCK_RADIUS = 0.46
ROCK_Z = -0.17            # stones sit at z=-0.17; pin distances include it (SPEC §1)
HOUSE_EDGE = 6.46         # pin distance < 6.46 -> in house (scoring uses <=)
Y_HACK = 126.0
Y_RELEASE = 120.0         # near back line: release point
Y_NEAR_TEE = 114.0
Y_NEAR_HOG = 93.0
Y_SPIN = 99.0             # handle applied when y <= 99
Y_FAR_HOG = 21.0
Y_HOGGED = 20.42          # a stone resting with y >= 20.42 that hit nothing is removed
SIDE_LIMIT = 6.54         # removed while moving if |x| > 6.54
BACK_LIMIT = -6.46        # removed while moving if y < -6.46
CENTRE_LINE_TOUCH = 0.46 + 0.25 / 12.0
DT = 0.01                 # Time.fixedDeltaTime

# --- physics -------------------------------------------------------------------------
MASS = 1.3841
INERTIA = 0.4 * MASS * ROCK_RADIUS ** 2   # PhysX sphere, 0.11715
D_2H = 72.0
D_2T = 93.0
ROTATIONS_T_LINE = 3.663
STOP_SPEED = 5.0 / 24.0
POST_HIT_SPEED_CUT = 5.0 / 24.0
CURL_COEF = 6.841289 / 20.0               # F_curl = CURL_COEF*m*k/v^1.25 (* curl/4.5 * s^4)
TORQUE_COEF = 0.02771                     # torque = TORQUE_COEF*k/sqrt(v)
RESTITUTION = 0.97
STONE_FRICTION = 0.15
RELEASE_FUDGE = 1.000928                  # applied to release speed when D < 1000

# --- weights (GameController.Df) -----------------------------------------------------
DF = [70, 72, 74, 76, 78, 80, 82, 84, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97,
      98, 99, 102, 105, 107.83, 111, 118, 131, 141.1, 153.33, 167.87, 185.25, 206.25, 232,
      263.5, 302.75, 352.5, 417, 501, 613, 770]
assert len(DF) == 41

WEIGHT_NAMES = [
    "0- hogged", "0 hog line", "0+ just over", "1 long guard", "1+ med-long guard",
    "2 medium guard", "2+ med-close guard", "3 close guard", "3+ close guard",
    "4- biting", "4 top 12ft", "4+ top 12/8ft", "5 top 8ft", "5+ top 8/4ft", "6 top 4ft",
    "7 T-line", "8 back 4ft", "8+ back 4/8ft", "9 back 8ft", "9+ back 8/12ft",
    "10 back 12ft", "11 back line", "takeout backline+", "takeout hack", "takeout hack+",
    "takeout board", "takeout board+", "takeout control-", "takeout control",
    "takeout control+", "takeout normal", "takeout normal+", "peel 9s", "peel 8.5s",
    "peel 8s", "peel 7.5s", "peel 7s", "peel 6.5s", "peel 6s", "peel 5.5s", "peel 5s",
]
assert len(WEIGHT_NAMES) == 41
DRAW_MAX_INDEX = 20       # isDrawOrGuard: index <= 20
TAP_MAX_INDEX = 22        # "Backline+": the heaviest weight read and graded as a tap or raise. "Hack"
                          # (23) and up are hits: the call reader and the grader share this limit.


def tee_broom_x(x: float, y: float = 0.0) -> float:
    """The broom on the tee line (y = 0) for a broom set at (x, y). The game throws along the line
    from the hack through the broom, so a broom clicked up or down the sheet is thrown on
    x*126/(126 - y) (GameController.DeliverRock; SPEC "Line"). The slider, keys and loaded cards
    leave y at 0."""
    x, y = float(x), float(y or 0.0)
    return x * Y_HACK / (Y_HACK - y) if y < Y_HACK - 1.0 else x


def tee_broom(d: dict) -> float:
    """Tee-line broom of a bridge message part that carries raw `broom_x` and (maybe) `broom_y`:
    the controls, a delivered call, the attempted broom of a shot result."""
    return tee_broom_x(d["broom_x"], d.get("broom_y") or 0.0)


def default_weight_tolerance(weight: int) -> int:
    """The game's auto tolerance on weight change: 0 light, 1 neutral, 2 heavy."""
    if weight <= 3:
        return 2
    if weight <= 6:
        return 1
    if weight <= 20:
        return 0
    return 1


# --- skills (TeamsSkills) ------------------------------------------------------------
LINE_2SIGMA = [0.0, 1 / 12, 1 / 6, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]          # feet
DRAW_WEIGHT_2SIGMA = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0]       # feet
TAKEOUT_WEIGHT_2SIGMA = [0.0, 0.125, 0.25, 0.375, 0.5, 0.75, 1.0, 1.25, 1.5]  # seconds
SWEEPER_STRENGTH_FT = [14.0, 12.0, 10.0, 8.0, 6.0, 4.0, 3.0, 2.0, 1.0]


# --- ice (IceSettings) ---------------------------------------------------------------
def ice_curl_ft(idx: int) -> float:
    return idx / 4.0


def ice_hog_to_hog_s(idx: int) -> float:
    return 12.0 + idx * 0.1


def ice_split_s(idx: int) -> float:
    return 2.0 + idx * 0.05


def ice_split_distance(split_type_idx: int) -> float:
    """27 ft for backline-to-hog (index 0), 21 ft for T-line-to-hog."""
    return 27.0 if split_type_idx == 0 else 21.0

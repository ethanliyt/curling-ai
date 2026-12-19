"""Physics replica of Chess On Ice 4.2 (docs/SPEC.md §2-3), compiled with numba.

Reproduces the game's fixed-step integration (dt = 0.01, semi-implicit Euler like PhysX)
and per-step force order. Free flight is ported exactly from Rock.cs/Physics.cs.
Collisions are PhysX in the game; here they are an impulse model whose few
parameters (COLL_*) are fitted against logged game shots (tools/m2_calibrate.py).

Stone state arrays (16 stones: index = team*8 + number):
  pos[16,2], vel[16,2], w[16] (spin about z; CCW > 0), alive[16] (in play, colliding),
  hit[16] (touched another stone), spun[16] (handle already applied), rot[16]
  (+1 CCW, -1 CW, 0 none: spin added at y <= 99 if not spun), team[16].
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit

from . import constants as C

# ---- parameter vector layout (float64 array passed to the jitted core) ---------------
P_K = 0             # friction coefficient k
P_A_THROWER = 1     # thrower-phase acceleration (usually negative)
P_CURL = 2          # feet of curl
P_WI = 3            # initial spin (rad/s)
P_SWEEP0 = 4        # sweep friction multiplier for team 0 when sweeping
P_SWEEP1 = 5        # ... team 1
P_E = 6             # restitution
P_MU = 7            # stone-stone friction
P_CONTACT = 8       # extra contact distance (speculative contacts)
P_BOUNCE = 9        # bounce threshold
P_MAXW = 10         # max angular velocity (Unity default 7)
P_SPEC_BOUNCE = 11  # 1: restitution may start on a speculative contact (PhysX style)
N_PARAMS = 12

# defaults for the fitted collision parameters (game material values)
COLL_DEFAULTS = {"e": C.RESTITUTION, "mu": C.STONE_FRICTION, "contact": 0.02, "spec_bounce": 1.0}


@dataclass
class Ice:
    """Ice settings as dropdown indices (what the game stores) plus derived physics."""
    curl_idx: int = 18
    hoghog_idx: int = 25
    split_idx: int = 34
    split_type: int = 0

    @property
    def curl_ft(self) -> float:
        return C.ice_curl_ft(self.curl_idx)

    @property
    def t_2h(self) -> float:
        return C.ice_hog_to_hog_s(self.hoghog_idx)

    @property
    def split_s(self) -> float:
        return C.ice_split_s(self.split_idx)

    def k(self) -> float:
        tf_t = self.t_2h / (1.0 - (1.0 - C.D_2H / C.D_2T) ** 0.6)
        vi_t = (5.0 / 3.0) * C.D_2T / tf_t
        return (2.0 / 3.0) * vi_t ** 1.5 / tf_t

    def vi_t(self) -> float:
        tf_t = self.t_2h / (1.0 - (1.0 - C.D_2H / C.D_2T) ** 0.6)
        return (5.0 / 3.0) * C.D_2T / tf_t

    def a_thrower(self) -> float:
        d_split = C.ice_split_distance(self.split_type)
        t = self.split_s
        return (d_split - self.vi_t() * t) / (-0.5 * t * t)

    def wi(self) -> float:
        k = self.k()
        tf99 = (2.0576131 * 99.0 ** 3 / k / k) ** 0.2
        return (5.0 / 3.0) * C.ROTATIONS_T_LINE * 2.0 * math.pi / tf99

    @staticmethod
    def from_state(ice: list[int]) -> "Ice":
        return Ice(int(ice[0]), int(ice[1]), int(ice[2]), int(ice[3]))


def make_params(ice: Ice, sweeper_strength_ft=(14.0, 14.0), coll: dict | None = None) -> np.ndarray:
    c = dict(COLL_DEFAULTS)
    if coll:
        c.update(coll)
    p = np.zeros(N_PARAMS)
    p[P_K] = ice.k()
    p[P_A_THROWER] = ice.a_thrower()
    p[P_CURL] = ice.curl_ft
    p[P_WI] = ice.wi()
    p[P_SWEEP0] = 86.0 / (86.0 + sweeper_strength_ft[0])
    p[P_SWEEP1] = 86.0 / (86.0 + sweeper_strength_ft[1])
    p[P_E] = c["e"]
    p[P_MU] = c["mu"]
    p[P_CONTACT] = c["contact"]
    p[P_BOUNCE] = 0.002
    p[P_MAXW] = 7.0
    p[P_SPEC_BOUNCE] = c["spec_bounce"]
    return p


@njit(cache=True)
def vi_of_distance(k, d):
    """Hog-line speed that travels distance d under deceleration k/sqrt(v)."""
    return (6.25 * k * k * d * d) ** 0.2


@njit(cache=True)
def df_of_speed(k, v):
    """Straight-line stopping distance from speed v (no sweeping)."""
    return 0.4 * v ** 2.5 / k


@njit(cache=True)
def release(p, broom_x, distance):
    """Release position and velocity for a thrown broom x (at y=0) and distance (SPEC §3)."""
    k = p[P_K]
    a = p[P_A_THROWER]
    x0 = broom_x * (126.0 - 120.0) / 126.0
    dx = broom_x - x0
    dy = 0.0 - 120.0
    n = math.sqrt(dx * dx + dy * dy)
    vh = vi_of_distance(k, distance)
    v0 = math.sqrt(max(vh * vh - 2.0 * a * 27.0, 0.0))
    if distance < 1000.0:
        v0 *= 1.000928
    return x0, 120.0, v0 * dx / n, v0 * dy / n


# sweep modes
SWEEP_NONE = 0
SWEEP_WEIGHT = 1
SWEEP_ALWAYS = 2


@njit(cache=True)
def simulate(pos, vel, w, alive, hit, spun, rot, team, p,
             shooter, sweep_mode, sweep_target_y, sweep_margin, call_dist_noisy,
             max_steps):
    """Run until every stone stops (or max_steps). Arrays are modified in place.

    sweep_* apply to the shooter's team; the sweeping decision uses the game's noisy
    sweeper estimate (SPEC §5): call_dist_noisy[j] is the noisy called distance used
    for the j-th 3-second update (pass an array of length >= 1).
    Returns the number of steps taken.
    """
    n = pos.shape[0]
    k = p[P_K]
    a_thr = p[P_A_THROWER]
    curl_scale = C_CURL * p[P_CURL] / 4.5
    wi = p[P_WI]
    e = p[P_E]
    mu = p[P_MU]
    cdist = 2.0 * R + p[P_CONTACT]
    bounce = p[P_BOUNCE]
    maxw = p[P_MAXW]
    spec_bounce = p[P_SPEC_BOUNCE] > 0.5
    inv_i = 1.0 / I_STONE
    m_t = 1.0 / (2.0 / M + 2.0 * R * R * inv_i)     # effective tangential mass
    last_speed = np.zeros(n)
    contact_prev = np.zeros((n, n), dtype=np.bool_)
    contact_now = np.zeros((n, n), dtype=np.bool_)
    alive_idx = np.zeros(n, dtype=np.int64)
    fx = np.zeros(n)
    fy = np.zeros(n)
    tz = np.zeros(n)
    sweeping = False
    sh_team = team[shooter] if shooter >= 0 else -1
    t_hog = 0.0
    est_y = 1e9
    v_est = 0.0          # speed implied by the sweepers' last read (dead reckoning between reads)
    gain = 0.0           # distance the controller's own sweeping has added so far (its own estimate)
    s_sh = p[P_SWEEP0] if sh_team == 0 else p[P_SWEEP1]
    upd = 0
    steps = 0
    for step in range(max_steps):
        any_moving = False
        # ---- Rock.FixedUpdate for each moving stone ------------------------------------
        for i in range(n):
            fx[i] = 0.0
            fy[i] = 0.0
            tz[i] = 0.0
            if not alive[i]:
                last_speed[i] = 0.0
                continue
            sp = math.sqrt(vel[i, 0] * vel[i, 0] + vel[i, 1] * vel[i, 1])
            last_speed[i] = sp
            if sp <= 0.0:
                continue
            # handle at release
            if (not spun[i]) and pos[i, 1] <= 99.0:
                spun[i] = True
                w[i] += rot[i] * wi
            # out of bounds while moving
            if pos[i, 0] < -6.54 or pos[i, 0] > 6.54 or pos[i, 1] < -6.46:
                vel[i, 0] = 0.0
                vel[i, 1] = 0.0
                w[i] = 0.0
                alive[i] = False
                continue
            # stop if almost stopped (+ hog rule)
            if sp < STOP:
                vel[i, 0] = 0.0
                vel[i, 1] = 0.0
                w[i] = 0.0
                if pos[i, 1] >= 20.42 and not hit[i]:
                    alive[i] = False
                elif pos[i, 0] < -6.54 or pos[i, 0] > 6.54 or pos[i, 1] < -6.46:
                    alive[i] = False
                continue
            any_moving = True
            ux = vel[i, 0] / sp
            uy = vel[i, 1] / sp
            if pos[i, 1] > 93.0:
                fx[i] = M * a_thr * ux
                fy[i] = M * a_thr * uy
            else:
                s = 1.0
                if sweeping and team[i] == sh_team:
                    s = p[P_SWEEP0] if team[i] == 0 else p[P_SWEEP1]
                fric = M * k / math.sqrt(sp) * s
                ws = 0.0
                if w[i] > 1e-5:
                    ws = 1.0
                elif w[i] < -1e-5:
                    ws = -1.0
                curl = 0.0
                if w[i] != 0.0:
                    curl = curl_scale * M * k / sp ** 1.25 * s * s * s * s
                # cross((0,0,ws), (ux,uy,0)) = (-ws*uy, ws*ux)
                fx[i] = -fric * ux + curl * (-ws * uy)
                fy[i] = -fric * uy + curl * (ws * ux)
            # torque: -w_hat * kT/sqrt(v)
            if w[i] > 1e-5:
                tz[i] = -TORQUE * k / math.sqrt(sp)
            elif w[i] < -1e-5:
                tz[i] = TORQUE * k / math.sqrt(sp)
        if not any_moving:
            break
        steps += 1
        # ---- sweeping decision (bridge controller, uses the game's noisy estimate) -----
        if shooter >= 0 and alive[shooter]:
            sy = pos[shooter, 1]
            ssp = last_speed[shooter]
            if sy <= 93.0 and ssp > 0.0:
                t_hog += DT
                # game: update at hog-to-stop times 0.01, 3, 6, ... s
                if t_hog <= DT * 1.5 or (t_hog % 3.0) <= DT:
                    j = upd if upd < call_dist_noisy.shape[0] else call_dist_noisy.shape[0] - 1
                    called_y = 93.0 - call_dist_noisy[j]
                    true_y = sy - df_of_speed(k, ssp)
                    frac = (true_y - sy) / (true_y - 93.0)
                    est_y = true_y + (called_y - true_y) * frac
                    upd += 1
                    # The read is a blend of the original call (which knows nothing of the
                    # sweeping since) and the truth, so it misses the share f of the sweeping
                    # gain; f is estimated from the read itself, as the bridge must.
                    if gain > 0.0 and est_y < sy:
                        f_read = (sy - est_y) / (93.0 - est_y)
                        est_y -= f_read * gain
                    d_rem = sy - est_y
                    v_est = (d_rem * k / 0.4) ** 0.4 if d_rem > 0.0 else 0.0
            want = False
            if sweep_mode == SWEEP_WEIGHT and sy <= 93.0 and not hit[shooter]:
                want = est_y > sweep_target_y + sweep_margin
            elif sweep_mode == SWEEP_ALWAYS and sy <= 93.0 and not hit[shooter]:
                want = True
            sweeping = want
            # Between the sweepers' reads (every 3 s) the controller dead-reckons its own effect:
            # from the speed its last read implies, sweeping moves the expected stop on by
            # (1 - s) * v per second. Without this, a guard 1 ft light got 3 s of sweeping (2-3 ft)
            # right after the hog line and overshot. Same rule as the bridge (Bridge.StepSweep).
            if sweep_mode == SWEEP_WEIGHT and v_est > 0.0:
                if sweeping:
                    est_y -= (1.0 - s_sh) * v_est * DT
                    gain += (1.0 - s_sh) * v_est * DT
                v_est -= (s_sh if sweeping else 1.0) * k / math.sqrt(v_est) * DT
                if v_est < 0.0:
                    v_est = 0.0
        else:
            sweeping = False
        # ---- PhysX step: integrate velocities ---------------------------------------
        for i in range(n):
            if not alive[i]:
                continue
            vel[i, 0] += fx[i] / M * DT
            vel[i, 1] += fy[i] / M * DT
            w[i] += tz[i] * inv_i * DT
            if w[i] > maxw:
                w[i] = maxw
            elif w[i] < -maxw:
                w[i] = -maxw
        # ---- contacts (detected on start-of-step positions) -------------------------
        na = 0
        for i in range(n):
            if alive[i]:
                alive_idx[na] = i
                na += 1
        for a in range(na):
            i = alive_idx[a]
            for b in range(a + 1, na):
                contact_now[i, alive_idx[b]] = False
        for a in range(na):
            i = alive_idx[a]
            mi = vel[i, 0] != 0.0 or vel[i, 1] != 0.0
            for b in range(a + 1, na):
                j = alive_idx[b]
                if not mi and vel[j, 0] == 0.0 and vel[j, 1] == 0.0:
                    continue
                dx = pos[j, 0] - pos[i, 0]
                if dx >= cdist or dx <= -cdist:
                    continue
                dy = pos[j, 1] - pos[i, 1]
                if dy >= cdist or dy <= -cdist:
                    continue
                d = math.sqrt(dx * dx + dy * dy)
                if d >= cdist or d <= 1e-9:
                    continue
                # PhysX generated a contact for this pair -> Unity's OnCollisionEnter fires
                # this step even if no impulse is applied yet (speculative contact).
                contact_now[i, j] = True
                nx = dx / d
                ny = dy / d
                sep = d - 2.0 * R
                vrx = vel[j, 0] - vel[i, 0]
                vry = vel[j, 1] - vel[i, 1]
                vn = vrx * nx + vry * ny            # < 0: approaching
                colliding = (-vn * DT) > sep         # will touch within this step
                if not colliding:
                    continue
                if vn < -bounce and (sep <= 0.0 or spec_bounce):
                    target = -e * vn
                else:
                    target = max(0.0, -sep / DT) if sep > 0.0 else 0.0
                    if vn >= target:
                        continue
                jn = (target - vn) * (M * 0.5)       # normal impulse (equal masses)
                if jn <= 0.0:
                    continue
                vel[i, 0] -= jn / M * nx
                vel[i, 1] -= jn / M * ny
                vel[j, 0] += jn / M * nx
                vel[j, 1] += jn / M * ny
                # friction at the contact point (tangent t = (-ny, nx))
                tx = -ny
                ty = nx
                vt = (vel[j, 0] - vel[i, 0]) * tx + (vel[j, 1] - vel[i, 1]) * ty \
                    - R * (w[i] + w[j])
                jt = -vt * m_t
                lim = mu * jn
                if jt > lim:
                    jt = lim
                elif jt < -lim:
                    jt = -lim
                vel[i, 0] -= jt / M * tx
                vel[i, 1] -= jt / M * ty
                vel[j, 0] += jt / M * tx
                vel[j, 1] += jt / M * ty
                w[i] -= jt * R * inv_i
                w[j] -= jt * R * inv_i
                hit[i] = True
                hit[j] = True
        # ---- integrate positions --------------------------------------------------------
        for i in range(n):
            if alive[i]:
                pos[i, 0] += vel[i, 0] * DT
                pos[i, 1] += vel[i, 1] * DT
        # ---- OnCollisionEnter (new contacts only): struck stone loses 5/24 ft/s ---------
        for a in range(na):
            i = alive_idx[a]
            for b in range(a + 1, na):
                j = alive_idx[b]
                if contact_now[i, j] and not contact_prev[i, j]:
                    if last_speed[i] > 0.0:
                        _cut(vel, j)
                    if last_speed[j] > 0.0:
                        _cut(vel, i)
                contact_prev[i, j] = contact_now[i, j]
    return steps


@njit(cache=True)
def _cut(vel, j):
    sp = math.sqrt(vel[j, 0] * vel[j, 0] + vel[j, 1] * vel[j, 1])
    if sp > CUT:
        f = (sp - CUT) / sp
        vel[j, 0] *= f
        vel[j, 1] *= f
    else:
        vel[j, 0] = 0.0
        vel[j, 1] = 0.0


# constants captured by the jitted functions
M = C.MASS
R = C.ROCK_RADIUS
I_STONE = C.INERTIA
DT = C.DT
STOP = C.STOP_SPEED
CUT = C.POST_HIT_SPEED_CUT
TORQUE = C.TORQUE_COEF
C_CURL = C.CURL_COEF


# ---- convenience wrappers ------------------------------------------------------------

class Position:
    """A snapshot of all 16 stones (game coordinates) for one moment of an end."""

    def __init__(self):
        self.pos = np.zeros((16, 2))
        self.alive = np.zeros(16, dtype=np.bool_)
        self.pos[:, 1] = 200.0  # not on the sheet

    @staticmethod
    def from_final(final: list) -> "Position":
        """From a bridge shot_result 'final' list: [team, n, x, y, complete]."""
        p = Position()
        for t, nn, x, y, *_ in final:
            i = t * 8 + nn
            p.pos[i] = (x, y)
            p.alive[i] = (y <= 120.0) and (-6.54 < x < 6.54) and (y > -6.46)
        return p

    @staticmethod
    def from_state(state: dict) -> "Position":
        p = Position()
        for s in state["stones"]:
            i = s["team"] * 8 + s["n"]
            p.pos[i] = (s["x"], s["y"])
            p.alive[i] = bool(s["in_play"]) and not s.get("in_hack", False)
        return p

    def copy(self) -> "Position":
        q = Position()
        q.pos[:] = self.pos
        q.alive[:] = self.alive
        return q


TEAM = np.array([0] * 8 + [1] * 8, dtype=np.int64)


def throw(position: Position, shooter: int, broom_x: float, distance: float, cw: bool,
          params: np.ndarray, sweep_mode: int = SWEEP_NONE, sweep_target_y: float = 0.0,
          sweep_margin: float = 0.25, call_dist_noisy: np.ndarray | None = None,
          max_steps: int = 20000, prespun: np.ndarray | None = None):
    """Simulate one delivery from `position`; returns (final Position, steps, hit flags)."""
    pos = position.pos.copy()
    alive = position.alive.copy()
    vel = np.zeros((16, 2))
    w = np.zeros(16)
    hit = np.zeros(16, dtype=np.bool_)
    spun = np.ones(16, dtype=np.bool_) if prespun is None else prespun.copy()
    rot = np.zeros(16)
    x0, y0, vx, vy = release(params, broom_x, distance)
    pos[shooter] = (x0, y0)
    vel[shooter] = (vx, vy)
    alive[shooter] = True
    spun[shooter] = False
    rot[shooter] = -1.0 if cw else 1.0
    if call_dist_noisy is None:
        call_dist_noisy = np.array([distance])
    steps = simulate(pos, vel, w, alive, hit, spun, rot, TEAM, params, shooter,
                     sweep_mode, sweep_target_y, sweep_margin, call_dist_noisy, max_steps)
    out = Position()
    out.pos[:] = pos
    out.alive[:] = alive
    return out, steps, hit

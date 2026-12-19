"""Precomputed single-stone paths and fast inverse solving.

For each weight index (41) and handle (CW/CCW) the noise-free path of a stone thrown at
broom x = 0 is simulated once with the exact replica. Because friction acts along the velocity
and curl perpendicular to it, a throw at broom x is (to within ~0.05 ft) the broom-0 path
rotated about the hack (0, 126). That turns "draw to a spot" and "pass through a point" into
1-D lookups; callers refine with the exact simulator where accuracy matters.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import constants as C
from .physics import Position, throw

HACK = np.array([0.0, 126.0])
HANDLES = (False, True)    # cw flag: False = CCW (index 0), True = CW (index 1)


def _rot(phi: float) -> np.ndarray:
    c, s = math.cos(phi), math.sin(phi)
    return np.array([[c, -s], [s, c]])


def broom_to_phi(bx: float) -> float:
    return math.atan2(bx, 126.0)


def phi_to_broom(phi: float) -> float:
    return 126.0 * math.tan(phi)


@dataclass
class Path:
    pts: np.ndarray        # (n, 2) path points (every step) for broom x = 0
    rho: np.ndarray        # distance of each point from the hack (monotonic)
    final: np.ndarray      # resting point (or last point if it left the sheet)
    stopped: bool          # True if it came to rest in play


class PathTable:
    def __init__(self, params: np.ndarray, stride: int = 2):
        self.params = params
        self.paths: dict[tuple[int, bool], Path] = {}
        for w in range(41):
            for cw in HANDLES:
                self.paths[(w, cw)] = self._trace(w, cw, stride)

    def _trace(self, w: int, cw: bool, stride: int) -> Path:
        # trace by repeated short simulations: record positions with a probe
        pts = []
        pos = Position()
        from .physics import release, simulate, TEAM, SWEEP_NONE
        x0, y0, vx, vy = release(self.params, 0.0, C.DF[w])
        p = np.zeros((16, 2))
        p[:, 1] = 200.0
        v = np.zeros((16, 2))
        wv = np.zeros(16)
        alive = np.zeros(16, dtype=np.bool_)
        hit = np.zeros(16, dtype=np.bool_)
        spun = np.ones(16, dtype=np.bool_)
        rot = np.zeros(16)
        p[0] = (x0, y0)
        v[0] = (vx, vy)
        alive[0] = True
        spun[0] = False
        rot[0] = -1.0 if cw else 1.0
        cd = np.array([C.DF[w]])
        while True:
            pts.append(p[0].copy())
            steps = simulate(p, v, wv, alive, hit, spun, rot, TEAM, self.params, 0,
                             SWEEP_NONE, 0.0, 0.25, cd, stride)
            if steps < stride or not alive[0]:
                pts.append(p[0].copy())
                break
        pts = np.array(pts)
        rho = np.hypot(pts[:, 0] - HACK[0], pts[:, 1] - HACK[1])
        rho = np.maximum.accumulate(rho)
        return Path(pts, rho, pts[-1].copy(), bool(alive[0]))

    # ---- forward ------------------------------------------------------------------------
    def final_position(self, w: int, cw: bool, bx: float) -> tuple[np.ndarray, bool]:
        path = self.paths[(w, cw)]
        r = _rot(broom_to_phi(bx))
        return HACK + r @ (path.final - HACK), path.stopped

    def rotated_points(self, w: int, cw: bool, bx: float) -> np.ndarray:
        path = self.paths[(w, cw)]
        r = _rot(broom_to_phi(bx))
        return HACK + (path.pts - HACK) @ r.T

    # ---- inverse ------------------------------------------------------------------------
    def broom_for_final(self, w: int, cw: bool, target) -> float:
        """Broom x so the noise-free resting point lies on the ray from the hack to target."""
        path = self.paths[(w, cw)]
        v0 = path.final - HACK
        vt = np.asarray(target, float) - HACK
        phi = math.atan2(vt[0], -vt[1]) - math.atan2(v0[0], -v0[1])
        return phi_to_broom(phi)

    def point_at_rho(self, w: int, cw: bool, rho: float):
        """Point and unit tangent on the broom-0 path at distance rho from the hack."""
        path = self.paths[(w, cw)]
        i = int(np.searchsorted(path.rho, rho))
        i = min(max(i, 1), len(path.pts) - 1)
        r0, r1 = path.rho[i - 1], path.rho[i]
        f = 0.0 if r1 <= r0 else (rho - r0) / (r1 - r0)
        p = path.pts[i - 1] + f * (path.pts[i] - path.pts[i - 1])
        t = path.pts[i] - path.pts[i - 1]
        n = np.hypot(*t)
        return p, (t / n if n > 0 else np.array([0.0, -1.0]))

    def broom_through(self, w: int, cw: bool, point) -> float | None:
        """Broom x so the noise-free path passes through `point` (None if it stops short)."""
        path = self.paths[(w, cw)]
        vp = np.asarray(point, float) - HACK
        rho = float(np.hypot(*vp))
        if rho > path.rho[-1]:
            return None
        q, _ = self.point_at_rho(w, cw, rho)
        vq = q - HACK
        phi = math.atan2(vp[0], -vp[1]) - math.atan2(vq[0], -vq[1])
        return phi_to_broom(phi)

    def broom_for_hit(self, w: int, cw: bool, stone, offset: float) -> float | None:
        """Broom x so the shooter's centre passes `offset` ft to the side of `stone`'s centre when
        level with it. offset 0 = nose hit; offset > 0 = on the stone's smaller-x side (its left as
        shown), so the shooter rolls LEFT (toward smaller x) and the stone goes right; offset < 0 =
        the mirror image (the shooter rolls right)."""
        s = np.asarray(stone, float)
        bx = self.broom_through(w, cw, s)
        if bx is None:
            return None
        for _ in range(2):
            pts = self.rotated_points(w, cw, bx)
            # tangent of the rotated path near the stone
            d = np.hypot(pts[:, 0] - s[0], pts[:, 1] - s[1])
            i = int(np.argmin(d))
            i = min(max(i, 1), len(pts) - 1)
            t = pts[i] - pts[i - 1]
            t /= max(np.hypot(*t), 1e-9)
            nrm = np.array([-t[1], t[0]])       # across the path: +x for a stone running down the sheet
            aim = s - offset * nrm
            nb = self.broom_through(w, cw, aim)
            if nb is None:
                return None
            bx = nb
        return bx

    def first_blocker(self, w: int, cw: bool, bx: float, pos: np.ndarray, alive: np.ndarray,
                      ignore=(), until_rho: float | None = None) -> int:
        """Index of the first stone the noise-free path would touch, or -1."""
        pts = self.rotated_points(w, cw, bx)
        if until_rho is not None:
            rho = np.hypot(pts[:, 0] - HACK[0], pts[:, 1] - HACK[1])
            pts = pts[rho <= until_rho]
        best, best_k = -1, len(pts) + 1
        for i in range(16):
            if not alive[i] or i in ignore:
                continue
            d = np.hypot(pts[:, 0] - pos[i, 0], pts[:, 1] - pos[i, 1])
            hit = np.nonzero(d < 2 * C.ROCK_RADIUS)[0]
            if len(hit) and hit[0] < best_k:
                best, best_k = i, hit[0]
        return best

    def draw_weight_for(self, target, cw: bool, max_short: float = 2.5) -> int:
        """Draw weight whose noise-free rest point is at, or up to max_short ft short of, the
        target's distance from the hack (sweeping can add distance). Returns -1 if none."""
        rt = float(np.hypot(*(np.asarray(target, float) - HACK)))
        best, best_gap = -1, math.inf
        for w in range(0, C.DRAW_MAX_INDEX + 2):
            path = self.paths[(w, cw)]
            if not path.stopped:
                continue
            rf = float(np.hypot(*(path.final - HACK)))
            gap = rt - rf          # > 0: stops short of the target
            if -0.3 <= gap <= max_short and gap < best_gap:
                best, best_gap = w, gap
        return best

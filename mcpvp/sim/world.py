"""Per-environment voxel grid and a vectorised port of 1.8.9 Entity.moveEntity.

Only full cubes exist. Coordinates are block units with feet height 0 on top of block y=-1.
"""
from __future__ import annotations

import numpy as np

HALF_WIDTH = float(np.float32(0.6)) / 2.0    # Entity.setPosition: width is a float
HEIGHT = float(np.float32(1.8))
STEP_HEIGHT = float(np.float32(0.6))         # EntityPlayer step height
SNEAK_STEP = 0.05                            # edge back-off increment in moveEntity
SNEAK_PROBE = -1.0                           # how far below the feet sneaking looks for support


REACH_BLOCK = 4.5                            # PlayerControllerMP.getBlockReachDistance, survival
# EnumFacing index -> outward normal: down, up, north, south, west, east
NORMALS = np.array([[0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1], [-1, 0, 0], [1, 0, 0]], np.int64)
RAY_STEPS = 24                               # cells a 4.5-block ray can cross, with margin


def box_at(pos):
    """Bounding boxes (lo, hi) for feet positions (..., 3), as Entity.setPosition builds them."""
    lo = pos + np.array([-HALF_WIDTH, 0.0, -HALF_WIDTH])
    hi = pos + np.array([HALF_WIDTH, HEIGHT, HALF_WIDTH])
    return lo, hi


def _clip(lo, hi, cells, solid, d, ax):
    """AxisAlignedBB.calculate{X,Y,Z}Offset against every solid cell at once."""
    ov = solid
    for a in range(3):
        if a != ax:
            ov = ov & (hi[:, None, a] > cells[..., a]) & (lo[:, None, a] < cells[..., a] + 1.0)
    ahead = cells[..., ax] - hi[:, None, ax]
    behind = cells[..., ax] + 1.0 - lo[:, None, ax]
    up = np.where(ov & (ahead >= 0), ahead, np.inf).min(1)
    dn = np.where(ov & (behind <= 0), behind, -np.inf).max(1)
    return np.where(d > 0, np.minimum(d, up), np.where(d < 0, np.maximum(d, dn), d))


def _shift(lo, hi, d, ax):
    lo, hi = lo.copy(), hi.copy()
    lo[:, ax] += d
    hi[:, ax] += d
    return lo, hi


# Plane order of Block.collisionRayTrace and the EnumFacing each plane reports.
_TRACE_PLANES = ((0, 0.0, 4), (0, 1.0, 5), (1, 0.0, 0), (1, 1.0, 1), (2, 0.0, 2), (2, 1.0, 3))
_PARALLEL_SQ = float(np.float32(1.0e-7))     # Vec3.getIntermediateWith*Value rejects flatter segments


def _cube_trace(a, b, cell):
    """Block.collisionRayTrace for a full cube: nearest face plane the segment a->b crosses.

    Returns (hit, side, point) for (m, 3) segment ends and int cells.
    """
    m = len(a)
    c = cell.astype(np.float64)
    la, lb = a - c, b - c
    d = lb - la
    best = np.full(m, np.inf)
    hit = np.zeros(m, bool)
    side = np.ones(m, np.int64)
    point = a.copy()
    for ax, plane, face in _TRACE_PLANES:
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (plane - la[:, ax]) / d[:, ax]
        ok = (d[:, ax] * d[:, ax] >= _PARALLEL_SQ) & ~(t < 0.0) & ~(t > 1.0)
        q = la + d * np.where(ok, t, 0.0)[:, None]
        for o in range(3):
            if o != ax:
                ok &= (q[:, o] >= 0.0) & (q[:, o] <= 1.0)
        dist = ((q - la) ** 2).sum(1)
        take = ok & (dist < best)
        best[take], side[take], point[take] = dist[take], face, (q + c)[take]
        hit |= take
    return hit, side, point


class Voxels:
    def __init__(self, n, size, origin):
        self.size = np.array(size, np.int64)
        self.org = np.array(origin, np.int64)
        self.occ = np.zeros((n,) + tuple(size), bool)

    def set(self, env, cells, value=True):
        """Set blocks; cells is (..., 3) ints in world coordinates. Out-of-grid cells are ignored."""
        idx = np.asarray(cells, np.int64) - self.org
        ok = ((idx >= 0) & (idx < self.size)).all(-1)
        env = np.broadcast_to(env, idx.shape[:-1])
        self.occ[env[ok], idx[ok][:, 0], idx[ok][:, 1], idx[ok][:, 2]] = value
        return ok

    def solid(self, env, cells):
        """Occupancy for env (m,) and int cells (m, K, 3); outside the grid is air."""
        idx = cells - self.org
        ok = ((idx >= 0) & (idx < self.size)).all(-1)
        idx = np.clip(idx, 0, self.size - 1)
        return self.occ[env[:, None], idx[..., 0], idx[..., 1], idx[..., 2]] & ok

    def _window(self, env, lo, hi):
        """Cells World.getCollidingBoundingBoxes would visit for the query boxes."""
        c0 = np.floor(lo).astype(np.int64)
        c1 = np.floor(hi + 1.0).astype(np.int64)
        span = (c1 - c0).max(0)
        grid = np.stack(np.meshgrid(*[np.arange(s) for s in span], indexing="ij"), -1).reshape(-1, 3)
        cells = c0[:, None, :] + grid[None]
        solid = self.solid(env, cells) & (cells < c1[:, None, :]).all(-1)
        return cells.astype(np.float64), solid

    def free(self, env, lo, hi):
        """True where the box intersects no block (strict overlap, as AxisAlignedBB.intersectsWith)."""
        cells, solid = self._window(env, lo, hi)
        hit = solid & ((hi[:, None, :] > cells) & (lo[:, None, :] < cells + 1.0)).all(-1)
        return ~hit.any(1)

    def _sneak_clamp(self, env, lo, hi, d):
        """Shrink horizontal motion in 0.05 steps until the player stays above a block."""
        def back_off(v):
            small = (v < SNEAK_STEP) & (v >= -SNEAK_STEP)
            return np.where(small, 0.0, np.where(v > 0, v - SNEAK_STEP, v + SNEAK_STEP))

        def unsupported(idx, dx, dz):
            off = np.stack([dx, np.full(len(idx), SNEAK_PROBE), dz], 1)
            return self.free(env[idx], lo[idx] + off, hi[idx] + off)

        zero = np.zeros(len(env))
        for ax in (0, 2):
            act = np.flatnonzero(d[:, ax] != 0)
            while len(act):
                v = d[act, ax]
                un = unsupported(act, v if ax == 0 else zero[act], v if ax == 2 else zero[act])
                act = act[un]
                d[act, ax] = back_off(d[act, ax])
                act = act[d[act, ax] != 0]
        act = np.flatnonzero((d[:, 0] != 0) & (d[:, 2] != 0))
        while len(act):
            act = act[unsupported(act, d[act, 0], d[act, 2])]
            d[act, 0] = back_off(d[act, 0])
            d[act, 2] = back_off(d[act, 2])
            act = act[(d[act, 0] != 0) & (d[act, 2] != 0)]
        return d

    def _resolve(self, lo, hi, cells, solid, d, order_box=None):
        """Y, then X, then Z clipping; returns the moved box and the clipped offsets."""
        out = np.empty_like(d)
        ybox = (lo, hi) if order_box is None else order_box
        out[:, 1] = _clip(*ybox, cells, solid, d[:, 1], 1)
        lo, hi = _shift(lo, hi, out[:, 1], 1)
        out[:, 0] = _clip(lo, hi, cells, solid, d[:, 0], 0)
        lo, hi = _shift(lo, hi, out[:, 0], 0)
        out[:, 2] = _clip(lo, hi, cells, solid, d[:, 2], 2)
        lo, hi = _shift(lo, hi, out[:, 2], 2)
        return lo, hi, out

    def move(self, env, lo, hi, d, on_ground, sneak):
        """Entity.moveEntity for m players. Returns (lo, hi, wanted, moved).

        `wanted` is the motion after sneak edge clamping; comparing it with `moved` gives the
        collision flags exactly as the game derives them.
        """
        d = d.copy()
        edge = np.flatnonzero(on_ground & sneak)
        if len(edge):
            d[edge] = self._sneak_clamp(env[edge], lo[edge], hi[edge], d[edge])
        want = d.copy()
        cells, solid = self._window(env, np.minimum(lo, lo + d), np.maximum(hi, hi + d))
        nlo, nhi, mv = self._resolve(lo, hi, cells, solid, d)
        grounded = on_ground | ((want[:, 1] != mv[:, 1]) & (want[:, 1] < 0))
        st = np.flatnonzero(grounded & ((want[:, 0] != mv[:, 0]) | (want[:, 2] != mv[:, 2])))
        if len(st):
            e, l0, h0 = env[st], lo[st], hi[st]
            up = want[st].copy()
            up[:, 1] = STEP_HEIGHT
            cells, solid = self._window(e, np.minimum(l0, l0 + up), np.maximum(h0, h0 + up))
            flat = up.copy()
            flat[:, 1] = 0.0
            swept = (np.minimum(l0, l0 + flat), np.maximum(h0, h0 + flat))
            la, ha, ma = self._resolve(l0, h0, cells, solid, up, order_box=swept)
            lb, hb, mb = self._resolve(l0, h0, cells, solid, up)
            pick_a = (ma[:, 0] ** 2 + ma[:, 2] ** 2) > (mb[:, 0] ** 2 + mb[:, 2] ** 2)
            ls, hs = np.where(pick_a[:, None], la, lb), np.where(pick_a[:, None], ha, hb)
            ms = np.where(pick_a[:, None], ma, mb)
            down = _clip(ls, hs, cells, solid, -ms[:, 1], 1)
            ls, hs = _shift(ls, hs, down, 1)
            ms[:, 1] = down
            keep = (mv[st, 0] ** 2 + mv[st, 2] ** 2) >= (ms[:, 0] ** 2 + ms[:, 2] ** 2)
            use = st[~keep]
            nlo[use], nhi[use], mv[use] = ls[~keep], hs[~keep], ms[~keep]
        return nlo, nhi, want, mv

    def raytrace(self, env, a, b):
        """World.rayTraceBlocks for full cubes. Returns (hit, cell, side, point)."""
        a = a.copy()
        m = len(env)
        end = np.floor(b).astype(np.int64)
        cur = np.floor(a).astype(np.int64)
        rows = np.arange(m)
        # The eye's own cell is tested first; from inside a block the ray reports the face it leaves by.
        hit, side, point = _cube_trace(a, b, cur)
        hit &= self.solid(env, cur[:, None, :])[:, 0]
        cell = cur.copy()
        live = ~hit
        for _ in range(RAY_STEPS):
            live &= ~(cur == end).all(1)
            if not live.any():
                break
            fwd, back = end > cur, end < cur
            bound = np.where(fwd, cur + 1.0, cur + 0.0)
            delta = b - a
            with np.errstate(divide="ignore", invalid="ignore"):
                t = np.where(fwd | back, (bound - a) / delta, 999.0)
            t = np.where((t == 0) & np.signbit(t), -1.0e-4, t)
            ax = np.where((t[:, 0] < t[:, 1]) & (t[:, 0] < t[:, 2]), 0, np.where(t[:, 1] < t[:, 2], 1, 2))
            tt = t[rows, ax]
            na = a + delta * tt[:, None]
            na[rows, ax] = bound[rows, ax]
            toward = fwd[rows, ax]
            nc = np.floor(na).astype(np.int64)
            nc[rows, ax] -= np.where(toward, 0, 1)
            a = np.where(live[:, None], na, a)
            cur = np.where(live[:, None], nc, cur)
            # Block.collisionRayTrace decides the face; a ray clipping a corner can pass a solid cell.
            got, s_, p_ = _cube_trace(a, b, cur)
            got &= live & self.solid(env, cur[:, None, :])[:, 0]
            cell[got], side[got], point[got] = cur[got], s_[got], p_[got]
            hit |= got
            live &= ~got
        return hit, cell, side, point

    def in_grid(self, cells):
        idx = cells - self.org
        return ((idx >= 0) & (idx < self.size)).all(-1)

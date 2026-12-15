"""Bridging exercise: cross a void between two platforms by placing blocks.

One learner per environment (the simulator's second player is parked out of the way). The
learner uses the duel's player-level controls plus a hotbar choice, and observes what a player
standing there can see: its own state, the goal platform, the block under its crosshair and the
blocks within a few cells of its feet. Nothing here scripts the bridging itself.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mcpvp.rl.env import ACTION_DIMS as DUEL_ACTION_DIMS
from mcpvp.rl.env import PITCH_BINS, POS_SCALE, VEL_SCALE, YAW_BINS, wrap
from mcpvp.sim.duel import DuelSim, Rules
from mcpvp.sim.world import REACH_BLOCK, box_at

# The duel's nine axes plus the hotbar slot (0 sword, 1 blocks).
ACTION_DIMS = DUEL_ACTION_DIMS + (2,)
PLATFORM_HALF = 1                 # platforms are 3x3 cells
FLOOR_Y = -1                      # block layer whose top is feet height 0
PATCH = 3                         # terrain is observed PATCH cells either side of the feet cell
PATCH_LAYERS = (FLOOR_Y, FLOOR_Y + 1)
PARK = (-18, FLOOR_Y, -18)        # cell holding up the unused second player
VOID_Y = -4.0
AXES = np.array([[0, 1], [0, -1], [2, 1], [2, -1]])   # (axis, sign) of the four bridge directions
MOTOR_OBS = 5                     # the hand's current turn rate (yaw, pitch) and held movement keys
OBS_DIM = 37 + len(PATCH_LAYERS) * (2 * PATCH + 1) ** 2 + MOTOR_OBS


@dataclass
class BridgeCfg:
    gap: tuple = (2, 4)           # inclusive range of air cells between the platforms
    blocks: int = 32
    max_ticks: int = 1200
    success: float = 1.0
    fall: float = -1.0
    extend: float = 0.1           # per cell the bridge front advances toward the goal
    progress: float = 0.02        # per block walked toward the goal (potential based)
    tick: float = 0.0             # per tick; negative makes standing still until the time limit cost something
    # Fractions of episodes that start somewhere other than the platform centre. These only
    # change where practice starts; evaluation uses plain starts.
    edge_start: float = 0.0       # at the lip of the start platform, back to the goal, looking down
    partial_start: float = 0.0    # on the end of a partly built bridge
    # The same hand as the duel (mcpvp.rl.env.HumanCfg): the mouse has inertia and noise, and keys
    # sometimes land a tick late. All zero is the exact, machine-like hand.
    mouse_lag: float = 1.0        # share of the gap to the wanted turn rate closed each tick
    mouse_noise: float = 0.0      # std of the turn-rate error, as a fraction of the turn rate
    key_jitter: float = 0.0       # chance a key press or release lands one tick (50 ms) late
    jerk_cost: float = 0.0        # per degree/tick of change in turn rate
    key_cost: float = 0.0         # per movement, jump, sprint or sneak key changing state
    slot_cost: float = 0.0        # per hotbar switch: nobody swaps items several times a second
    use_gap: tuple = (0, 0)       # idle ticks after a right click, drawn per click; (1, 2) is 6.7 to 10 clicks/s


class BridgeEnv:
    def __init__(self, n: int, cfg: BridgeCfg | None = None, seed: int = 0):
        self.n, self.cfg = n, cfg or BridgeCfg()
        c = self.cfg
        self.sim = DuelSim(n, Rules(voxel=True, blocks=c.blocks, void_y=VOID_Y, max_ticks=c.max_ticks), seed)
        # No combat in this exercise, so the server half of the duel is not simulated.
        self.sim.server_enabled = False
        self.rng = np.random.default_rng(seed + 1)
        self.ar = np.arange(n)
        self.axis = np.zeros(n, np.int64)
        self.sign = np.ones(n, np.int64)
        self.gap = np.zeros(n, np.int64)
        self.front = np.zeros(n, np.int64)        # furthest lane cell toward the goal, in goal-ward cells
        self.sneak = np.zeros(n, bool)
        self.turn = np.zeros((n, 2))              # turn rate the hand is at, degrees per tick
        self.keys = np.zeros((n, 5), np.int64)    # forward, strafe (-1..1), jump, sprint, sneak as held
        self.use_wait = np.zeros(n, np.int64)     # ticks until the finger can right click again
        self.motor_cost = np.zeros(n)
        self.prev_d = np.zeros(n)
        self.placed = np.zeros(n, np.int64)
        self._reset(np.ones(n, bool))

    # ------------------------------------------------------------------ layout
    def _lane(self, env, u, lat):
        """World cell (len(env), 3) at goal-ward index u and lateral index lat on the floor layer."""
        out = np.full((len(env), 3), FLOOR_Y, np.int64)
        ax, sg = self.axis[env], self.sign[env]
        out[np.arange(len(env)), ax] = sg * u
        out[np.arange(len(env)), 2 - ax] = lat
        return out

    def _reset(self, mask):
        m = np.flatnonzero(mask)
        k = len(m)
        if not k:
            return
        s, c, rng = self.sim, self.cfg, self.rng
        s.reset(mask, dist=4.0, lat=0)
        pick = AXES[rng.integers(0, len(AXES), k)]
        self.axis[m], self.sign[m] = pick[:, 0], pick[:, 1]
        self.gap[m] = rng.integers(c.gap[0], c.gap[1] + 1, k)
        s.world.occ[m] = False
        s.world.set(m, np.tile(np.array(PARK), (k, 1)))
        h = PLATFORM_HALF
        for lat in range(-h, h + 1):
            for u in range(-h, h + 1):
                s.world.set(m, self._lane(m, u, lat))
                s.world.set(m, self._lane(m, self.gap[m] + 2 * h + 1 + u, lat))
        front = np.full(k, h)
        # Practice starts: a few blocks of bridge already laid.
        part = rng.random(k) < c.partial_start
        built = np.where(part, rng.integers(0, np.maximum(self.gap[m], 1)), 0)
        for b in range(1, int(built.max()) + 1 if k else 0):
            sel = built >= b
            s.world.set(m[sel], self._lane(m[sel], h + b, 0))
        front = front + built
        self.front[m] = front
        sg, ax = self.sign[m], self.axis[m]
        pos = np.zeros((k, 3))
        pos[:, 0] = 0.5 + rng.uniform(-0.3, 0.3, k)
        pos[:, 2] = 0.5 + rng.uniform(-0.3, 0.3, k)
        face = np.degrees(np.arctan2(-np.where(ax == 0, sg, 0), np.where(ax == 2, sg, 0)))   # yaw looking at the goal
        yaw = face + rng.uniform(-180, 180, k)
        pitch = np.zeros(k)
        edge = part | (rng.random(k) < c.edge_start)
        if edge.any():
            # Standing near the outer lip of the furthest block, turned away from the goal.
            lip = 0.5 + sg * (front + 0.5)
            along = lip - sg * rng.uniform(0.0, 0.6, k)
            e = np.flatnonzero(edge)
            pos[e, ax[e]] = along[e]
            pos[e, 2 - ax[e]] = 0.5 + rng.uniform(-0.2, 0.2, len(e))
            yaw[e] = face[e] + 180.0 + rng.uniform(-30, 30, len(e))
            pitch[e] = rng.uniform(60, 88, len(e))
        s.pos[m, 0] = pos
        s.pos[m, 1] = (PARK[0] + 0.5, 0.0, PARK[2] + 0.5)
        s.h_pos[m] = s.pos[m][:, :, None, :]
        s.bb_lo[m], s.bb_hi[m] = box_at(s.pos[m])
        s.yaw[m, 0], s.pitch[m, 0] = yaw, pitch
        self.sneak[m] = False
        self.turn[m] = 0.0
        self.use_wait[m] = 0
        self.keys[m] = 0
        self.placed[m] = 0
        self.prev_d[m] = self._goal_dist()[m]

    # ---------------------------------------------------------------- geometry
    def _goal(self):
        """Centre of the goal platform (n, 3) at feet height."""
        g = np.zeros((self.n, 3))
        g[:, 0] = g[:, 2] = 0.5
        g[self.ar, self.axis] += self.sign * (self.gap + 2 * PLATFORM_HALF + 1)
        return g

    def _goal_dist(self):
        d = self._goal() - self.sim.pos[:, 0]
        return np.hypot(d[:, 0], d[:, 2])

    def _on_goal(self):
        s = self.sim
        d = np.abs(self._goal() - s.pos[:, 0])
        reach = PLATFORM_HALF + 0.5
        return s.on_ground[:, 0] & (d[:, 0] < reach) & (d[:, 2] < reach) & (s.pos[:, 0, 1] > -0.01)

    def _front(self, env):
        """Furthest goal-ward floor cell in the centre lane-width that is solid, short of the goal."""
        best = self.front[env].copy()
        far = int(self.gap[env].max()) + PLATFORM_HALF if len(env) else 0
        for u in range(PLATFORM_HALF + 1, far + 1):
            for lat in range(-PLATFORM_HALF, PLATFORM_HALF + 1):
                solid = self.sim.world.solid(env, self._lane(env, u, lat)[:, None, :])[:, 0]
                ok = solid & (u <= self.gap[env] + PLATFORM_HALF)
                best = np.where(ok, np.maximum(best, u), best)
        return best

    # ------------------------------------------------------------- observation
    def obs(self):
        s = self.sim
        p, mot = s.pos[:, 0], s.mot[:, 0]
        yaw = s.yaw[:, 0].astype(np.float64)
        yr = np.radians(yaw)
        sy, cy = np.sin(yr), np.cos(yr)

        def local(v):  # world xz -> (forward, right) in the own view frame
            return -sy * v[:, 0] + cy * v[:, 2], -cy * v[:, 0] - sy * v[:, 2]

        rel = self._goal() - p
        gf, gr = local(rel)
        vf, vr = local(mot)
        err = np.radians(wrap(np.degrees(np.arctan2(-rel[:, 0], rel[:, 2])) - yaw))
        feet = np.floor(p).astype(np.int64)
        # Refresh the crosshair target for the pose the player is in now, not the one it clicked from.
        s._raycast(np.stack([self.sneak, np.zeros(self.n, bool)], 1))
        aim = s.aim_block[:, 0]
        side = np.where(aim[:, None], np.eye(6)[s.aim_side[:, 0]], 0.0)
        acell = np.where(aim[:, None], (s.aim_cell[:, 0] - feet) / 4.0, 0.0)
        gdir = np.zeros((self.n, 2))
        gdir[self.ar, self.axis // 2] = self.sign
        cols = [
            gf * POS_SCALE, gr * POS_SCALE, rel[:, 1] * 0.5, np.hypot(rel[:, 0], rel[:, 2]) * POS_SCALE,
            np.sin(err), np.cos(err), sy, cy, s.pitch[:, 0] / 90.0,
            vf * VEL_SCALE, vr * VEL_SCALE, mot[:, 1] * VEL_SCALE,
            s.on_ground[:, 0], s.sprint[:, 0], self.sneak, s.held[:, 0], s.blocks_left[:, 0] / self.cfg.blocks,
            s.use_delay[:, 0] / max(s.r.use_delay, 1), s.jump_ticks[:, 0] / 10.0, s.fall[:, 0] / 3.0, p[:, 1] * 0.5,
            p[:, 0] - feet[:, 0], p[:, 2] - feet[:, 2],
            aim, s.aim_dist[:, 0] / REACH_BLOCK, s.t / self.cfg.max_ticks,
        ]
        flat = np.stack([np.asarray(c, np.float32) for c in cols], -1)
        k = np.arange(-PATCH, PATCH + 1)
        off = np.stack(np.meshgrid(k, k, indexing="ij"), -1).reshape(-1, 2)
        patches = []
        for layer in PATCH_LAYERS:
            cells = np.empty((self.n, len(off), 3), np.int64)
            cells[..., 0] = feet[:, None, 0] + off[None, :, 0]
            cells[..., 1] = layer
            cells[..., 2] = feet[:, None, 2] + off[None, :, 1]
            patches.append(s.world.solid(self.ar, cells))
        hand = np.stack([self.turn[:, 0] / 45.0, self.turn[:, 1] / 20.0, self.keys[:, 0], self.keys[:, 1],
                         self.use_wait / max(self.cfg.use_gap[1], 1)], -1)
        o = np.concatenate([flat, side, acell, gdir] + patches + [hand], -1).astype(np.float32)
        assert o.shape[-1] == OBS_DIM
        return o

    # -------------------------------------------------------------------- step
    def motor(self, act):
        """Pass chosen actions (n, 10) through the hand; returns the DuelSim.step inputs of player 0."""
        c, rng = self.cfg, self.rng
        want = np.stack([YAW_BINS[act[:, 7]], PITCH_BINS[act[:, 8]]], -1).astype(np.float64)
        new = self.turn + c.mouse_lag * (want - self.turn)
        jerk = np.abs(new - self.turn).sum(-1)
        self.turn = new
        out = new * (1.0 + c.mouse_noise * rng.standard_normal(new.shape))
        chosen = np.stack([act[:, 0] - 1, act[:, 1] - 1, act[:, 2], act[:, 3], act[:, 4]], -1)
        late = rng.random(chosen.shape) < c.key_jitter
        keys = np.where(late, self.keys, chosen)
        self.motor_cost = (c.jerk_cost * jerk + c.key_cost * (keys != self.keys).sum(-1)
                           + c.slot_cost * (act[:, 9] != self.sim.held[:, 0]))
        self.keys = keys
        self.sneak = keys[:, 4] == 1
        use = (act[:, 6] == 1) & (self.use_wait == 0)
        self.use_wait = np.where(use, rng.integers(c.use_gap[0], c.use_gap[1] + 1, use.shape),
                                 np.maximum(self.use_wait - 1, 0))
        return (keys[:, 0], keys[:, 1], keys[:, 2] == 1, keys[:, 3] == 1, self.sneak, act[:, 5] == 1,
                use, out[:, 0].astype(np.float32), out[:, 1].astype(np.float32))

    def step(self, act):
        """act: int array (n, 10). Returns reward (n,), done (n,), info."""
        s, c, n = self.sim, self.cfg, self.n

        def two(x, idle=0):   # the parked player gets the idle value
            return np.stack([x, np.full(n, idle, x.dtype)], 1)

        s.step(*[two(x) for x in self.motor(act)], slot=two(act[:, 9].astype(np.int8)))
        put = s.ev["place"][:, 0]
        self.placed += put
        rew = c.tick - self.motor_cost
        e = np.flatnonzero(put)
        if len(e):
            new = self._front(e)
            rew[e] += c.extend * (new - self.front[e])
            self.front[e] = new
        d = self._goal_dist()
        rew += c.progress * np.clip(self.prev_d - d, -1, 1)
        won = self._on_goal()
        fell = s.pos[:, 0, 1] < VOID_Y
        timeout = s.t >= c.max_ticks
        done = won | fell | timeout
        rew[won] += c.success
        rew[fell & ~won] += c.fall
        info = dict(done=done.copy(), success=won.copy(), fell=fell & ~won, length=s.t.copy(), gap=self.gap.copy(),
                    placed=self.placed.copy(), front=self.front - PLATFORM_HALF)
        self._reset(done)
        self.prev_d = self._goal_dist()
        return rew.astype(np.float32), done, info

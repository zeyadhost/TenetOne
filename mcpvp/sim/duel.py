"""Vectorized Minecraft Java 1.8.9 melee duel simulator (flat platform).

Every constant and ordering rule here is ported from decompiled 1.8.9
(MCP stable_22 names) and is checked against traces produced by the real
game classes (see harness/java, tests/test_golden.py).  docs/mechanics.md
maps each rule to its source method.

Layout: arrays are (N, 2): N independent duels, two players each.
Scope (profile "vanilla-1.8.9"): walking/sprinting/sneaking/jumping on a
flat square platform, sword melee, sword blocking, knockback, hurt
immunity, crits, client/server split with per-player latency.
Not modelled: blocks/bridging, projectiles, potions, hunger/regen.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mcpvp.sim.world import HALF_WIDTH, NORMALS, REACH_BLOCK, Voxels, box_at

F = np.float32
_SIN = np.sin(np.arange(65536, dtype=np.float64) * np.pi * 2.0 / 65536.0).astype(F)
_K = F(10430.378)
PI_F = F(np.pi)


def rad(yaw):
    """yaw * (float)Math.PI / 180.0F, evaluated left to right as Java does.

    Folding the constants changes the last float bit, which can move MathHelper's sine
    table lookup by one entry.
    """
    return yaw * PI_F / F(180.0)
SPRINT_SPEED = F(np.float64(F(0.1)) * (1.0 + np.float64(F(0.3))))
AIR_SPRINT = F(np.float64(F(0.02)) + np.float64(F(0.02)) * 0.3)
HIST = 16  # ring length for packets / position history


def mh_sin(x):
    """MathHelper.sin: 65536-entry float table."""
    return _SIN[(np.asarray(x, F) * _K).astype(np.int32) & 65535]


def mh_cos(x):
    return _SIN[(np.asarray(x, F) * _K + F(16384.0)).astype(np.int32) & 65535]


@dataclass
class Rules:
    """Server/kit profile. Defaults are vanilla 1.8.9 with a diamond sword."""
    platform_half: float = 8.0      # half side of the square floor, blocks
    walls: bool = False             # True: solid walls at the edge (arena); False: fall off (sumo)
    open: bool = False              # True: endless flat ground, no walls and no edge (boxing)
    attack_damage: float = 8.0      # 1 base + 7 diamond sword
    armor_points: int = 0           # 0..20 (full diamond = 20)
    max_health: float = 20.0
    damage_enabled: bool = True     # False: sumo (only the fall kills)
    hits_to_win: int = 0            # >0: boxing (first to N hits)
    kb_h: float = 0.4               # EntityLivingBase.knockBack
    kb_v: float = 0.4
    kb_v_cap: float = 0.4
    kb_sprint_h: float = 0.5        # EntityPlayer.attackTargetEntityWithCurrentItem
    kb_sprint_v: float = 0.1
    reach: float = 3.0              # EntityRenderer.getMouseOver
    miss_delay: int = 10            # Minecraft.clickMouse leftClickCounter on an air swing
    max_hurt_resistant: int = 20
    entity_view_delay: int = 2      # tracker period (2 ticks) + interpolation, in ticks
    max_ticks: int = 1200           # 60 s
    voxel: bool = False             # True: block world with real collision instead of the analytic floor
    grid_size: tuple = (40, 24, 40)
    grid_origin: tuple = (-20, -12, -20)
    void_y: float = -1.0            # feet below this height count as fallen
    blocks: int = 0                 # placeable blocks each player starts with (voxel worlds)
    fist_damage: float = 1.0        # melee damage while holding blocks instead of the sword
    use_delay: int = 4              # Minecraft.rightClickDelayTimer after a right click


class DuelSim:
    def __init__(self, n: int, rules: Rules | None = None, seed: int = 0):
        self.n = n
        self.r = rules or Rules()
        self.rng = np.random.default_rng(seed)
        z = lambda *s, dt=np.float64: np.zeros((n, 2) + s, dt)
        self.pos, self.mot = z(3), z(3)
        self.yaw, self.pitch = z(dt=F), z(dt=F)
        self.on_ground = z(dt=bool)
        self.sprint = z(dt=bool)          # client sprint flag (data watcher)
        self.sprint_attr = z(dt=bool)     # sprinting speed modifier; self metadata can change the flag without it
        self.fed = np.ones((n, 2), bool)  # FoodStats.getFoodLevel() > 6: sprinting allowed
        self.air_sprint = z(dt=bool)      # sprint flag baked into jumpMovementFactor
        self.sent_sprint = z(dt=bool)     # EntityPlayerSP.serverSprintState
        self.srv_sprint = z(dt=bool)      # server-side flag (cleared by a sprint hit)
        # What the player can know of srv_sprint from their own inputs: true once a sprint
        # start has been sent, false again after they land a hit without re-sprinting.
        self.fresh = z(dt=bool)
        # Per-player attack reach. Everyone has r.reach; training-only sparring opponents
        # may be given more so the learner meets unfair fights. Never set for a live client.
        self.reach = np.full((n, 2), self.r.reach, np.float64)
        self.sprint_toggle = z(dt=np.int32)
        self.jump_ticks = z(dt=np.int32)
        self.click_delay = z(dt=np.int32)  # leftClickCounter
        self.using = z(dt=bool)           # sword block held (client)
        self.fall = z(dt=F)               # fallDistance
        self.health = z(dt=F)
        self.hrt = z(dt=np.int32)         # server hurtResistantTime
        self.last_dmg = z(dt=F)
        self.shadow_vy = z()              # server-side EntityPlayerMP.motionY
        self.hits = z(dt=np.int32)
        self.lat = z(dt=np.int32)         # one-way latency in ticks
        self.prev_fwd = z(dt=F)
        self.collided_h = z(dt=bool)
        self.held = z(dt=np.int8)         # hotbar item in hand: 0 sword, 1 blocks
        self.blocks_left = z(dt=np.int32)
        self.use_delay = z(dt=np.int32)   # rightClickDelayTimer
        self.prev_use = z(dt=bool)
        self.h_held = np.zeros((n, 2, HIST), np.int8)
        # ring buffers indexed by tick % HIST
        self.h_pos = np.zeros((n, 2, HIST, 3))
        self.h_yaw = np.zeros((n, 2, HIST), F)
        self.h_ground = np.zeros((n, 2, HIST), bool)
        self.h_fall = np.zeros((n, 2, HIST), F)
        self.h_block = np.zeros((n, 2, HIST), bool)
        self.q_attack = np.zeros((n, 2, HIST), bool)      # C02 sent at tick
        self.q_sprint = np.zeros((n, 2, HIST), np.int8)   # C0B: 1 start, -1 stop
        self.q_vel = np.zeros((n, 2, HIST, 3))            # S12 due at tick
        self.q_vel_f = np.zeros((n, 2, HIST), bool)
        self.t = np.zeros(n, np.int64)
        self.done = np.zeros(n, bool)
        self.winner = np.full(n, -1, np.int8)
        self.ev = {}
        self._ar = np.arange(n)
        self.world = Voxels(n, self.r.grid_size, self.r.grid_origin) if self.r.voxel else None
        self.template = self._arena() if self.r.voxel else None
        self.bb_lo, self.bb_hi = box_at(self.pos)
        # Live play: a real server replaces _server() and supplies the rendered opponent.
        self.server_enabled = True
        self.seen_override = None
        self.reset(np.ones(n, bool))

    def _arena(self):
        """Default block layout: square floor, optionally walled, matching the analytic arena."""
        r = self.r
        w = Voxels(1, r.grid_size, r.grid_origin)
        h = int(r.platform_half)
        ax = np.arange(-h, h)
        w.set(0, np.stack(np.meshgrid(ax, [-1], ax, indexing="ij"), -1).reshape(-1, 3))
        if r.walls:
            ring = np.arange(-h - 1, h + 1)
            for side in (-h - 1, h):
                for cells in (np.meshgrid([side], np.arange(4), ring, indexing="ij"), np.meshgrid(ring, np.arange(4), [side], indexing="ij")):
                    w.set(0, np.stack(cells, -1).reshape(-1, 3))
        return w.occ[0]

    # ------------------------------------------------------------------ reset
    def reset(self, mask, dist=None, lat=None, yaw_noise=180.0):
        m = np.flatnonzero(mask)
        k = len(m)
        if k == 0:
            return
        r = self.r
        d = self.rng.uniform(2.0, min(12.0, 1.6 * r.platform_half), k) if dist is None else np.broadcast_to(dist, (k,))
        ang = self.rng.uniform(0, 2 * np.pi, k)
        cx, cz = np.cos(ang) * d / 2, np.sin(ang) * d / 2
        for a in (self.pos, self.mot, self.h_pos, self.q_vel):
            a[m] = 0.0
        if self.world is not None:
            self.world.occ[m] = self.template
        self.pos[m, 0, 0], self.pos[m, 0, 2] = cx, cz
        self.pos[m, 1, 0], self.pos[m, 1, 2] = -cx, -cz
        self.h_pos[m] = self.pos[m][:, :, None, :]
        face = np.degrees(np.arctan2(cx, -cz))  # yaw looking from p0 to p1: -sin(yaw)=dx, cos(yaw)=dz
        noise = self.rng.uniform(-yaw_noise, yaw_noise, (k, 2))
        self.yaw[m, 0] = face + noise[:, 0]
        self.yaw[m, 1] = face + 180.0 + noise[:, 1]
        self.h_yaw[m] = self.yaw[m][:, :, None]
        self.pitch[m] = 0
        for a in (self.sprint, self.sprint_attr, self.air_sprint, self.sent_sprint, self.srv_sprint, self.fresh, self.using, self.collided_h,
                  self.h_fall, self.h_block, self.q_attack, self.q_vel_f):
            a[m] = False
        self.on_ground[m] = True
        self.h_ground[m] = True
        self.blocks_left[m] = r.blocks
        self.prev_use[m] = False
        for a in (self.held, self.use_delay, self.h_held):
            a[m] = 0
        for a in (self.sprint_toggle, self.jump_ticks, self.click_delay, self.hrt, self.hits,
                  self.q_sprint, self.fall, self.last_dmg, self.prev_fwd):
            a[m] = 0
        self.mot[m, :, 1] = -0.0784000015258789
        self.shadow_vy[m] = -0.0784000015258789
        self.health[m] = r.max_health
        self.lat[m] = self.rng.integers(0, 3, (k, 2)) if lat is None else lat
        self.t[m] = 0
        self.done[m] = False
        self.winner[m] = -1

    # ------------------------------------------------------------------- view
    def seen_opponent(self):
        """Opponent position as rendered on each client (delayed), (N,2,3)."""
        if self.seen_override is not None:
            return self.seen_override
        d = self.lat + self.lat[:, ::-1] + self.r.entity_view_delay
        idx = (self.t[:, None] - 1 - d) % HIST
        opp = self.h_pos[:, ::-1]
        return np.take_along_axis(opp, idx[:, :, None, None], 2)[:, :, 0]

    def _look(self):
        f = mh_cos(-self.yaw * F(0.017453292) - F(np.pi))
        f1 = mh_sin(-self.yaw * F(0.017453292) - F(np.pi))
        f2 = -mh_cos(-self.pitch * F(0.017453292))
        f3 = mh_sin(-self.pitch * F(0.017453292))
        return np.stack([f1 * f2, f3, f * f2], -1).astype(np.float64)

    def _raycast(self, sneak):
        """EntityRenderer.getMouseOver: returns (entity_hit, air_miss)."""
        eye = self.pos.copy()
        eye[..., 1] += np.where(sneak, 1.54, 1.62)
        d = self._look()
        c = self.seen_opponent()
        lo = c + np.array([-0.4, -0.1, -0.4])
        hi = c + np.array([0.4, 1.9, 0.4])
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / d
            t1, t2 = (lo - eye) * inv, (hi - eye) * inv
        par = d == 0
        inside_ax = (eye >= lo) & (eye <= hi)
        tmin = np.where(par, np.where(inside_ax, -np.inf, np.inf), np.minimum(t1, t2)).max(-1)
        tmax = np.where(par, np.where(inside_ax, np.inf, -np.inf), np.maximum(t1, t2)).min(-1)
        t_ent = np.maximum(tmin, 0.0)
        self.aim_t = t_ent      # distance along the look ray to the opponent's box
        if self.world is not None:
            e, dd = eye.reshape(-1, 3), d.reshape(-1, 3)
            bh, cell, side, pt = self.world.raytrace(np.repeat(self._ar, 2), e, e + dd * REACH_BLOCK)
            shape = self.pos.shape[:2]
            self.aim_block = bh.reshape(shape)
            self.aim_cell, self.aim_side = cell.reshape(shape + (3,)), side.reshape(shape)
            self.aim_pt = pt.reshape(shape + (3,))
            self.aim_dist = np.where(bh, np.sqrt(((pt - e) ** 2).sum(-1)), REACH_BLOCK).reshape(shape)
            hit = (tmax >= tmin) & (tmax >= 0) & (t_ent <= self.reach) & (t_ent < self.aim_dist)
            self.aim_block &= ~hit
            return hit, ~hit & ~self.aim_block
        with np.errstate(divide="ignore"):
            t_floor = np.where(d[..., 1] < 0, eye[..., 1] / -d[..., 1], np.inf)
        block = np.minimum(t_floor, REACH_BLOCK)
        hit = (tmax >= tmin) & (tmax >= 0) & (t_ent <= self.reach) & (t_ent < block)
        return hit, (~hit) & (t_floor > REACH_BLOCK)

    def _place(self, want):
        """ItemBlock.onItemUse for players in `want`; returns who placed a block."""
        placed = np.zeros_like(want)
        e, p = np.nonzero(want & self.aim_block & (self.blocks_left > 0))
        if len(e) == 0:
            return placed
        cell = self.aim_cell[e, p] + NORMALS[self.aim_side[e, p]]
        ok = self.world.in_grid(cell) & ~self.world.solid(e, cell[:, None, :])[:, 0]
        # World.checkNoEntityCollision: the new block may not overlap any player, the placer included.
        c = cell[:, None, :].astype(np.float64)
        ok &= ~((self.bb_hi[e] > c) & (self.bb_lo[e] < c + 1.0)).all(-1).any(1)
        e, p, cell = e[ok], p[ok], cell[ok]
        self.world.set(e, cell)
        self.blocks_left[e, p] -= 1
        placed[e, p] = True
        return placed

    # ------------------------------------------------------------------- step
    def step(self, fwd, strafe, jump, sprint_key, sneak, attack, use, dyaw, dpitch, slot=None, hit_sprint_gap=None):
        """One 50 ms tick. Inputs are (N,2); fwd/strafe in {-1,0,1}; dyaw/dpitch in degrees.

        `slot` selects the hotbar item (0 sword, 1 blocks); None keeps the current one.
        `hit_sprint_gap` is a live-client hand constraint: after a connected hit, do not
        re-sprint until the next tick. It resolves the vanilla metadata/attribute desync
        where the server has removed sprint speed but the client sprint flag still reads true.
        """
        r, t, ar = self.r, self.t, self._ar
        slot3 = np.broadcast_to((t % HIST)[:, None, None], (self.n, 2, 1))

        def put(a, v):
            if a.ndim == 3:
                np.put_along_axis(a, slot3, v[:, :, None], 2)
            else:
                np.put_along_axis(a, np.broadcast_to(slot3[..., None], (self.n, 2, 1, 3)), v[:, :, None, :], 2)
        ev = self.ev = dict(hit=np.zeros((self.n, 2), bool), crit=np.zeros((self.n, 2), bool),
                            sprint_hit=np.zeros((self.n, 2), bool), swing=np.zeros((self.n, 2), bool),
                            dmg=np.zeros((self.n, 2), F))
        # --- S12 velocity packets reaching clients (applied before the tick)
        vf = np.take_along_axis(self.q_vel_f, slot3, 2)[..., 0]
        if vf.any():
            v = np.take_along_axis(self.q_vel, np.broadcast_to(slot3[..., None], (self.n, 2, 1, 3)), 2)[:, :, 0]
            self.mot[vf] = v[vf]
            put(self.q_vel_f, np.zeros_like(vf))
        # --- mouse
        self.yaw += dyaw.astype(F)
        self.pitch = np.clip(self.pitch + dpitch.astype(F), -90, 90).astype(F)
        # --- Minecraft.runTick click handling
        self.click_delay = np.maximum(self.click_delay - 1, 0)
        self.use_delay = np.maximum(self.use_delay - 1, 0)
        if slot is not None:
            self.using &= slot == self.held     # switching items drops the sword block
            self.held = slot.astype(np.int8)
        was_using = self.using
        self.using = was_using & use
        can = ~was_using
        hit, air = self._raycast(sneak)
        swing = attack & can & (self.click_delay <= 0)
        ev["swing"] = swing
        c_hit = swing & hit
        self.click_delay[swing & air] = r.miss_delay
        put(self.q_attack, c_hit)
        ev["c_hit"] = c_hit
        slow = c_hit & self.sprint       # client-side attackTargetEntityWithCurrentItem
        self.mot[slow, 0] *= 0.6
        self.mot[slow, 2] *= 0.6
        self.sprint[slow] = False
        self.sprint_attr[slow] = False
        # rightClickMouse fires on a fresh press, or while held once the delay has run out.
        rclick = can & use & (~self.prev_use | (self.use_delay == 0))
        self.use_delay[rclick] = r.use_delay
        ev["rclick"], ev["aim_ent"] = rclick, hit
        self.prev_use = use.copy()
        self.using |= rclick & (self.held == 0)
        ev["place"] = self._place(rclick & (self.held == 1)) if self.world is not None else np.zeros_like(rclick)
        # --- EntityPlayerSP.onLivingUpdate
        self.sprint_toggle = np.maximum(self.sprint_toggle - 1, 0)
        mf = fwd.astype(F)
        ms = strafe.astype(F)
        mf = np.where(sneak, (mf * 0.3).astype(F), mf)
        ms = np.where(sneak, (ms * 0.3).astype(F), ms)
        mf = np.where(self.using, mf * F(0.2), mf)
        ms = np.where(self.using, ms * F(0.2), ms)
        self.sprint_toggle[self.using] = 0
        was_fwd = self.prev_fwd >= F(0.8)
        is_fwd = mf >= F(0.8)
        tap = self.on_ground & ~sneak & ~was_fwd & is_fwd & ~self.sprint & ~self.using
        arm = tap & (self.sprint_toggle <= 0) & ~sprint_key
        self.sprint_toggle[arm] = 7
        resprint_block = np.zeros((self.n, 2), bool) if hit_sprint_gap is None else hit_sprint_gap.astype(bool)
        start = ((tap & ~arm & self.fed) | (is_fwd & ~self.using & sprint_key & self.fed & ~self.sprint)) & ~(c_hit & resprint_block)
        self.sprint[start] = True
        self.sprint_attr[start] = True
        stop = self.sprint & (~is_fwd | self.collided_h | ~self.fed)
        self.sprint[stop] = False
        self.sprint_attr[stop] = False
        self.prev_fwd = mf
        # --- EntityLivingBase.onLivingUpdate
        self.jump_ticks = np.maximum(self.jump_ticks - 1, 0)
        self.mot[np.abs(self.mot) < 0.005] = 0.0
        j = jump & self.on_ground & (self.jump_ticks == 0)
        self.mot[..., 1] = np.where(j, 0.41999998688697815, self.mot[..., 1])
        js = j & self.sprint
        ry = self.yaw * F(0.017453292)
        self.mot[..., 0] -= np.where(js, mh_sin(ry) * F(0.2), 0)
        self.mot[..., 2] += np.where(js, mh_cos(ry) * F(0.2), 0)
        self.jump_ticks = np.where(j, 10, np.where(jump, self.jump_ticks, 0))
        ms, mf = ms * F(0.98), mf * F(0.98)
        # --- moveEntityWithHeading
        speed = np.where(self.sprint_attr, SPRINT_SPEED, F(0.1)).astype(F)
        fr = np.where(self.on_ground, F(0.6) * F(0.91), F(0.91)).astype(F)
        acc = np.where(self.on_ground, speed * (F(0.16277136) / (fr * fr * fr)),
                       np.where(self.air_sprint, AIR_SPRINT, F(0.02))).astype(F)
        mag = ms * ms + mf * mf
        go = mag >= F(1e-4)
        mag = np.maximum(np.sqrt(mag, dtype=F), F(1.0))
        k = acc / mag
        s_, f_ = ms * k, mf * k
        sy, cy = mh_sin(rad(self.yaw)), mh_cos(rad(self.yaw))
        self.mot[..., 0] += np.where(go, s_ * cy - f_ * sy, 0)
        self.mot[..., 2] += np.where(go, f_ * cy + s_ * sy, 0)
        self._move(sneak)
        # EntityPlayer.onLivingUpdate sets jumpMovementFactor after the move, so air control
        # follows the sprint flag one tick late.
        self.air_sprint = self.sprint.copy()
        self.mot[..., 1] = (self.mot[..., 1] - 0.08) * 0.9800000190734863
        self.mot[..., 0] *= fr
        self.mot[..., 2] *= fr
        # --- EntityPlayerSP.onUpdateWalkingPlayer: packets for this tick
        chg = self.sprint != self.sent_sprint
        put(self.q_sprint, np.where(chg, np.where(self.sprint, 1, -1), 0).astype(np.int8))
        self.sent_sprint = self.sprint.copy()
        self.fresh = np.where(chg, self.sprint, self.fresh & ~c_hit)
        put(self.h_pos, self.pos)
        for a, v in ((self.h_held, self.held), (self.h_yaw, self.yaw), (self.h_ground, self.on_ground), (self.h_fall, self.fall), (self.h_block, self.using)):
            put(a, v)
        # --- server: handle packets that were sent `lat` ticks ago
        if self.server_enabled:
            self._server()
        self.t += 1
        # --- termination
        fell = self.pos[..., 1] < r.void_y
        dead = self.health <= 0
        if r.hits_to_win > 0:
            dead = dead | (self.hits[:, ::-1] >= r.hits_to_win)
        lost = fell | dead
        end = lost.any(1) | (self.t >= r.max_ticks)
        new = end & ~self.done
        w = np.where(lost[:, 0] & ~lost[:, 1], 1, np.where(lost[:, 1] & ~lost[:, 0], 0, -1))
        self.winner[new] = w[new]
        self.done |= end
        return new

    def _move_voxel(self, sneak):
        n, p, m = self.n, self.pos.reshape(-1, 3), self.mot.reshape(-1, 3)
        lo, hi = self.bb_lo.reshape(-1, 3), self.bb_hi.reshape(-1, 3)
        # The box is the game's source of truth; rebuild it where something set pos directly.
        moved = (((lo[:, 0] + hi[:, 0]) / 2.0 != p[:, 0]) | (lo[:, 1] != p[:, 1]) | ((lo[:, 2] + hi[:, 2]) / 2.0 != p[:, 2]))
        if moved.any():
            lo[moved], hi[moved] = box_at(p[moved])
        env = np.repeat(self._ar, 2)
        lo, hi, want, mv = self.world.move(env, lo, hi, m, self.on_ground.reshape(-1), sneak.reshape(-1))
        self.bb_lo, self.bb_hi = lo.reshape(n, 2, 3), hi.reshape(n, 2, 3)
        self.pos[..., 0] = (self.bb_lo[..., 0] + self.bb_hi[..., 0]) / 2.0
        self.pos[..., 1] = self.bb_lo[..., 1]
        self.pos[..., 2] = (self.bb_lo[..., 2] + self.bb_hi[..., 2]) / 2.0
        hit = want != mv
        self.collided_h = (hit[:, 0] | hit[:, 2]).reshape(n, 2)
        self.on_ground = (hit[:, 1] & (want[:, 1] < 0)).reshape(n, 2)
        dy = mv[:, 1].reshape(n, 2)
        self.fall = np.where(self.on_ground, F(0), np.where(dy < 0, self.fall - dy.astype(F), self.fall)).astype(F)
        m[hit] = 0.0

    def _move(self, sneak):
        if self.world is not None:
            return self._move_voxel(sneak)
        r = self.r
        # The hitbox half-width is a float in the game; a wall stop computed with 0.3 leaves the
        # box 1e-8 inside the wall on the server, which then rejects fast moves along it.
        lim = r.platform_half + HALF_WIDTH
        p, m = self.pos, self.mot
        sup = np.ones_like(self.on_ground) if r.open else (np.abs(p[..., 0]) < lim) & (np.abs(p[..., 2]) < lim)
        ny = p[..., 1] + m[..., 1]
        land = sup & (p[..., 1] >= 0) & (ny < 0)
        ny = np.where(land, 0.0, ny)
        nx, nz = p[..., 0] + m[..., 0], p[..., 2] + m[..., 2]
        self.collided_h = np.zeros_like(self.on_ground)
        hold = (sneak & self.on_ground) if not r.walls else np.ones_like(self.on_ground)
        edge = (lim - 1e-3) if not r.walls else (r.platform_half - HALF_WIDTH - 1e-3)
        for ax, nv in (() if r.open else ((0, nx), (2, nz))):
            c = np.clip(nv, -edge, edge)
            blk = hold & (c != nv)
            nv[...] = np.where(blk, c, nv)
            if r.walls:
                self.collided_h |= blk
                m[..., ax] = np.where(blk, 0.0, m[..., ax])
        dy = ny - p[..., 1]
        self.on_ground = land & (m[..., 1] < 0)
        self.fall = np.where(self.on_ground, F(0), np.where(dy < 0, self.fall - dy.astype(F), self.fall)).astype(F)
        m[..., 1] = np.where(land, 0.0, m[..., 1])
        p[..., 0], p[..., 1], p[..., 2] = nx, ny, nz

    def _server(self):
        r, t, ar, ev = self.r, self.t, self._ar, self.ev
        self.hrt = np.maximum(self.hrt - 1, 0)
        order = self.rng.integers(0, 2, self.n)
        for turn in range(2):
            a = order ^ turn                       # attacker index per env
            v = 1 - a
            s = t - self.lat[ar, a]                # tick whose packets arrive now
            ok = (s >= 0) & ~self.done
            si, pi = s % HIST, (s - 1) % HIST
            atk = self.q_attack[ar, a, si] & ok
            sv = np.maximum(t - self.lat[ar, v] - (turn == 0), 0) % HIST   # victim's latest packet
            if atk.any():
                ap, vp = self.h_pos[ar, a, pi], self.h_pos[ar, v, sv]
                dsq = ((ap - vp) ** 2).sum(-1)
                spr = self.srv_sprint[ar, a]
                crit = (self.h_fall[ar, a, pi] > 0) & ~self.h_ground[ar, a, pi]
                base = np.where(self.h_held[ar, a, si] == 0, F(r.attack_damage), F(r.fist_damage)).astype(F)
                dmg = np.where(crit, base * F(1.5), base).astype(F)
                immune = self.hrt[ar, v] > r.max_hurt_resistant / 2.0
                land = atk & (dsq < 36.0) & ~(immune & (dmg <= self.last_dmg[ar, v])) & (self.health[ar, v] > 0)
                fresh = land & ~immune
                eff = np.where(immune, dmg - self.last_dmg[ar, v], dmg)
                blocking = self.h_block[ar, v, sv]
                eff = np.where(blocking & (eff > 0), (F(1.0) + eff) * F(0.5), eff)
                eff = (eff * F(25 - r.armor_points) / F(25.0)).astype(F)
                if not r.damage_enabled:
                    eff = np.zeros_like(eff)
                L = np.flatnonzero(land)
                self.last_dmg[L, v[L]] = dmg[L]
                self.health[L, v[L]] -= eff[L]
                ev["dmg"][L, a[L]] = eff[L]
                Fh = np.flatnonzero(fresh)
                if len(Fh):
                    av, vv = a[Fh], v[Fh]
                    self.hrt[Fh, vv] = r.max_hurt_resistant
                    self.hits[Fh, av] += 1
                    ev["hit"][Fh, av] = True
                    ev["crit"][Fh, av] = crit[Fh]
                    dx, dz = ap[Fh, 0] - vp[Fh, 0], ap[Fh, 2] - vp[Fh, 2]
                    tiny = dx * dx + dz * dz < 1e-4
                    dx = np.where(tiny, 0.01, dx)
                    dist = np.sqrt(dx * dx + dz * dz).astype(F)
                    vel = np.zeros((len(Fh), 3))
                    vel[:, 0] = -dx / dist * F(r.kb_h)
                    vel[:, 2] = -dz / dist * F(r.kb_h)
                    vel[:, 1] = np.minimum(self.shadow_vy[Fh, vv] / 2.0 + F(r.kb_v), F(r.kb_v_cap))
                    sp = spr[Fh]
                    ya = rad(self.h_yaw[Fh, av, pi[Fh]])
                    vel[:, 0] += np.where(sp, -mh_sin(ya) * F(r.kb_sprint_h), 0)
                    vel[:, 2] += np.where(sp, mh_cos(ya) * F(r.kb_sprint_h), 0)
                    vel[:, 1] += np.where(sp, r.kb_sprint_v, 0)
                    ev["sprint_hit"][Fh, av] = sp
                    self.srv_sprint[Fh[sp], av[sp]] = False
                    vel = np.trunc(np.clip(vel, -3.9, 3.9) * 8000.0) / 8000.0
                    due = (t[Fh] + self.lat[Fh, vv] + 1) % HIST
                    self.q_vel[Fh, vv, due] = vel
                    self.q_vel_f[Fh, vv, due] = True
            q = np.where(ok, self.q_sprint[ar, a, si], 0)
            self.srv_sprint[ar, a] = np.where(q == 1, True, np.where(q == -1, False, self.srv_sprint[ar, a]))
            g = self.h_ground[ar, a, si]
            self.shadow_vy[ar, a] = np.where(g, -0.0784000015258789, (self.shadow_vy[ar, a] - 0.08) * 0.9800000190734863)

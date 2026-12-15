"""Bridge across a gap on a real 1.8 server with the bridging policy, through the same client as the fighter.

The course (direction and gap) is told to the player the way a person is shown it; every block after
that is tracked from what the client itself places and what the server says changed.
"""
from __future__ import annotations

import struct
import threading
from types import SimpleNamespace

import numpy as np
import torch

from mcpvp.live.agent import LiveAgent
from mcpvp.live.protocol import Connection
from mcpvp.rl.bridge import ACTION_DIMS, OBS_DIM, PARK, PLATFORM_HALF, VOID_Y, BridgeCfg, BridgeEnv
from mcpvp.rl.env import PITCH_BINS, YAW_BINS, HumanCfg
from mcpvp.rl.model import Policy, fit_obs

IDLE = np.array([1, 1, 0, 0, 0, 0, 0, len(YAW_BINS) // 2, len(PITCH_BINS) // 2, 0])
BLOCK_ID = 1            # stone
BLOCK_SLOT = 1          # hotbar slot the policy holds blocks in
WINDOW_HOTBAR = 36      # inventory-window index of hotbar slot 0
NO_BLOCK = struct.pack(">qB", -1, 255)
SETTLE_TICKS = 10       # ticks to stand still after being put on the course


def block_pos(x, y, z):
    return struct.pack(">Q", ((int(x) & 0x3FFFFFF) << 38) | ((int(y) & 0xFFF) << 26) | (int(z) & 0x3FFFFFF))


def read_pos(v):
    def signed(u, bits):
        return u - (1 << bits) if u >> (bits - 1) else u
    return signed(v >> 38, 26), signed((v >> 26) & 0xFFF, 12), signed(v & 0x3FFFFFF, 26)


class LiveBridge(LiveAgent):
    def __init__(self, host, port, name, checkpoint, origin=(0, 100, 0), log=None):
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        cfg = ck["cfg"]
        self.policy = Policy(cfg["hidden"], OBS_DIM, ACTION_DIMS)
        self.policy.load_state_dict(fit_obs(ck["model"], OBS_DIM)[0])
        self.policy.eval()
        self.name, self.origin, self.log = name, np.array(origin, float), log or (lambda *a: None)
        self.on_inputs = self.on_hit = None
        self.benv = BridgeEnv(1, BridgeCfg(**dict(cfg["env"], edge_start=0.0, partial_start=0.0)))
        self.sim = self.benv.sim
        self.sim.seen_override = np.zeros((1, 2, 3))
        self.rules = self.sim.r
        # The fighter's bookkeeping the shared client touches; none of it applies to a lone bridger.
        z = lambda: np.zeros((1, 2), np.int32)
        self.env = SimpleNamespace(hurt=z(), opp_hurt=z(), run=z(), opp_run=z(), hm=HumanCfg(reaction=0),
                                   reset_motor=lambda m: None, note_hits=lambda a, b: None)
        self.seen = []
        self.conn = Connection(host, port, name)
        self.park = np.array([PARK[0] + 0.5, 0.0, PARK[2] + 0.5])
        self.eid, self.spawned, self.respawn_in, self.dead_ticks = None, False, 0, 0
        self.rng = np.random.default_rng()
        self.ents, self.opp, self.health = {}, None, 20.0
        self.last, self.pos_ticks, self.sent_sneak, self.sent_block, self.settle = None, 0, False, False, 0
        self.stats = dict(ticks=0, teleports=0, swings=0, attacks=0, opp_hurt=0, own_hurt=0, deaths=0,
                          placed=0, rejected=0)
        self.lock = threading.Lock()
        self.sent_held = 0
        self.stack = 0            # blocks the server says are in the block slot
        self.going = False
        self.result = None        # "success", "fell" or "timeout" once a run is over
        self.run_ticks = 0
        self.course(2, 1, 4)

    # ---------------------------------------------------------------- course
    def course(self, axis, sign, gap):
        """A new run: which way the far platform lies and how far. Call before the server builds it."""
        with self.lock:
            b = self.benv
            b.axis[:], b.sign[:], b.gap[:] = axis, sign, gap
            self._layout()
            self.going, self.result = False, None

    def start(self):
        with self.lock:
            b, s = self.benv, self.sim
            b.front[:], b.placed[:], b.sneak[:] = PLATFORM_HALF, 0, False
            s.t[:] = 0
            self.run_ticks, self.settle = 0, SETTLE_TICKS
            self.going, self.result = True, None

    def _layout(self):
        b, w, m = self.benv, self.sim.world, np.array([0])
        w.occ[:] = False
        w.set(m, np.array([PARK]))
        h = PLATFORM_HALF
        for lat in range(-h, h + 1):
            for u in range(-h, h + 1):
                w.set(m, b._lane(m, u, lat))
                w.set(m, b._lane(m, b.gap[m] + 2 * h + 1 + u, lat))

    def _teleport(self, x, y, z, yaw, pitch, rel=0):
        first = not self.spawned
        super()._teleport(x, y, z, yaw, pitch, rel)
        if first:      # a new body: the simulator forgot the world with it
            self._layout()
            self.sim.blocks_left[0, 0] = self.stack
            self.sent_held = 0

    def _lost(self):
        self.settle = SETTLE_TICKS

    # --------------------------------------------------------------- inbound
    def _set_block(self, x, y, z, state):
        cell = np.array([[x, y, z]]) - self.origin.astype(np.int64)
        w = self.sim.world
        if w.in_grid(cell)[0]:
            solid = (state >> 4) != 0
            if bool(w.solid(np.array([0]), cell[:, None, :])[0, 0]) != solid:
                self.stats["rejected"] += 1     # the server disagreed with what the client had there
                self.log("block", self.stats["ticks"], cell[0].tolist(), solid)
            w.set(np.array([0]), cell, solid)

    def _slot(self, r):
        """One item stack off the wire: (id, count), or (-1, 0) for an empty slot."""
        item = r.take("h")
        if item < 0:
            return -1, 0
        count, _ = r.take("bh")
        if r.take("b") != 0:
            raise ValueError("item with NBT in the inventory")
        return item, count

    def _other(self, pid, r):
        if pid == 0x23:
            x, y, z = read_pos(r.take("Q"))
            self._set_block(x, y, z, r.varint())
        elif pid == 0x22:
            cx, cz = r.take("ii")
            for _ in range(r.varint()):
                xz, y = r.take("BB")
                self._set_block(cx * 16 + (xz >> 4), y, cz * 16 + (xz & 15), r.varint())
        elif pid == 0x2F:
            win, slot = r.take("bh")
            item, count = self._slot(r)
            if win == 0 and slot == WINDOW_HOTBAR + BLOCK_SLOT:
                self._stack(item, count)
        elif pid == 0x30:
            win, n = r.take("Bh")
            for i in range(n):
                item, count = self._slot(r)
                if win == 0 and i == WINDOW_HOTBAR + BLOCK_SLOT:
                    self._stack(item, count)

    def _stack(self, item, count):
        self.stack = count if item == BLOCK_ID else 0
        self.sim.blocks_left[0, 0] = self.stack

    # -------------------------------------------------------------- outbound
    def _decide(self):
        b, s = self.benv, self.sim
        s.seen_override[0] = self.park
        s.done[:] = False
        a = IDLE
        with self.lock:
            if self.going and self.result is None:
                if b._on_goal()[0]:
                    self.result = "success"
                elif s.pos[0, 0, 1] < VOID_Y:
                    self.result = "fell"
                elif self.run_ticks >= b.cfg.max_ticks:
                    self.result = "timeout"
                elif self.settle == 0:
                    s.t[:] = self.run_ticks
                    with torch.no_grad():
                        a = self.policy.act(torch.from_numpy(b.obs()), greedy=True)[0][0].numpy()
                    self.run_ticks += 1
            self.settle = max(self.settle - 1, 0)
        s.t[:] = min(self.run_ticks, b.cfg.max_ticks - 1)
        hand = b.motor(a[None])

        def two(v):   # the parked second player does nothing
            v = np.asarray(v)
            return np.array([[v, np.zeros((), v.dtype)]])

        self.held_before = int(s.blocks_left[0, 0])
        inputs = tuple(two(x[0]) for x in hand)
        return inputs, dict(slot=two(np.int8(a[9])))

    def _use_packets(self):
        s = self.sim
        held = int(s.held[0, 0])
        if held != self.sent_held:      # PlayerControllerMP.syncCurrentPlayItem
            self.conn.send(0x09, struct.pack(">h", held))
            self.sent_held = held
        if not s.ev["rclick"][0, 0]:
            return
        if held == BLOCK_SLOT:
            if self.held_before <= 0:
                return                  # an empty hand right-clicking a block sends nothing we model
            item = struct.pack(">hbhb", BLOCK_ID, self.held_before, 0, 0)
            if s.ev["place"][0, 0]:
                # Minecraft.rightClickMouse on a block the item can go on: place, then swing.
                cell = s.aim_cell[0, 0]
                at = np.clip((s.aim_pt[0, 0] - cell) * 16.0, 0, 16).astype(np.uint8)
                wc = cell + self.origin.astype(np.int64)
                self.conn.send(0x08, block_pos(*wc) + struct.pack(">B", int(s.aim_side[0, 0])) + item + bytes(at))
                self.conn.send(0x0A)
                self.stats["placed"] += 1
                self.benv.placed += 1
                self.benv.front[:] = self.benv._front(np.array([0]))
            else:
                # Nothing to place on (or no room): the item is "used" on air, which a block ignores.
                self.conn.send(0x08, NO_BLOCK + item + b"\x00\x00\x00")
        else:
            super()._use_packets()

"""Runs a trained policy as a player on a real 1.8.9 server.

The agent is an ordinary protocol-47 client: it simulates its own movement with the same
1.8.9 physics as training, reads only what the server sends to every client, and sends the
packets a vanilla client would send for the same key and mouse input.
"""
from __future__ import annotations

import struct
import time

import numpy as np
import torch

from mcpvp.live.protocol import Connection, string, varint
from collections import deque

from mcpvp.rl.env import HURT_TICKS, OBS_DIM, PITCH_BINS, YAW_BINS, DuelEnv, HumanCfg, RewardCfg
from mcpvp.rl.model import Policy, fit_obs
from mcpvp.sim.duel import Rules

TICK = 0.05
FAR = np.array([0.0, 0.0, 1000.0])   # parking spot for the unused second sim slot
SETTLE_TICKS = 4     # on top of the reaction time: ticks to find the opponent after a teleport or spawn
SCENE_JUMP = 2.0     # blocks: a teleport further than this is a new scene, not a correction
DEATH_TICKS = 20               # EntityLivingBase.onDeathUpdate: the body is removed when deathTime reaches 20
RESPAWN_BUTTON_TICKS = 20      # GuiGameOver: the respawn button is dead for its first 20 ticks
RESPAWN_CLICK_TICKS = (6, 17)  # then the time a hand takes to click it, drawn per death
JUMP_FP = 8 * 32     # an entity teleport further than this (1/32 block) is a command, not walking
REST = (1, 1, 0, 0, 0, 0, 0, len(YAW_BINS) // 2, len(PITCH_BINS) // 2)   # no keys, no click, mouse still
BRAND, LOCALE, VIEW_DISTANCE, SKIN_PARTS = "vanilla", "en_US", 12, 0x7F   # vanilla client defaults
SWORD_SLOT = struct.pack(">hbhb", 276, 1, 0, 0)   # diamond sword, count 1, no NBT
SPRINT_MODIFIER_UUID = bytes.fromhex("662a6b8dda3e4c1c881396ea6097278d")


class _LiveEnv(DuelEnv):
    """DuelEnv whose opponent view comes from server entity packets instead of the simulator."""

    def _seen(self, back=0):
        o = self.live
        pos = np.zeros((self.n, 2, 3))
        pos[:, 0] = o["prev"] if back else o["pos"]
        pos[:, 1] = self.sim.pos[:, 0]
        z = lambda v, dt: np.tile(np.array([[v, 0]], dt), (self.n, 1))
        return pos, z(o["yaw"], np.float32), z(o["ground"], bool), z(o["block"], bool)

CLOCK_HOLD, CLOCK_BACK = 384, 128     # ticks; CLOCK_BACK is a multiple of the simulator's history ring


class LiveAgent:
    def __init__(self, host, port, name, checkpoint, arena=(0.0, 4.0, 0.0), rules=None, seed=0, log=None,
                 conn=None, n=1, human=None):
        """`conn`, `n` and `human` let a recording be replayed through the same client model:
        no socket, no policy, and `n` copies of the simulator to try inputs in."""
        self.name, self.origin, self.log = name, np.array(arena, float), log or (lambda *a: None)
        self.on_inputs = None   # called with the hand's outputs each tick, for traces
        self.on_hit = None      # called with 0 when the agent lands a hit, 1 when it takes one
        ck = {}
        if checkpoint is not None:
            ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
            state = ck["model"] if "model" in ck else ck
            hidden = [state[k].shape[0] for k in state
                      if k.startswith("actor.") and k.endswith(".weight") and state[k].ndim == 2][:-1]
            state, _ = fit_obs(state)
            self.policy = Policy(hidden)
            self.policy.load_state_dict(state)
            self.policy.eval()
            torch.manual_seed(seed)
        self.rules = rules or Rules(walls=True, armor_points=20, max_ticks=2400)
        self.env = _LiveEnv.__new__(_LiveEnv)
        self.env.live = dict(pos=FAR.copy(), prev=FAR.copy(), yaw=0.0, ground=True, block=False)
        # Same hand and eye limits the checkpoint trained with.
        human = human or HumanCfg(**(ck.get("cfg", {}).get("human", {}) if isinstance(ck.get("cfg"), dict) else {}))
        DuelEnv.__init__(self.env, n, self.rules, RewardCfg(), seed=seed, max_latency=0, human=human)
        self.seen = deque(maxlen=human.reaction + 2)   # rendered opponent states, newest last
        self.sim = self.env.sim
        self.sim.server_enabled = False
        self.sim.seen_override = np.zeros((n, 2, 3))
        self.conn = conn or Connection(host, port, name)
        self.park = FAR
        self.eid = None
        self.spawned = False
        self.respawn_in = 0
        self.dead_ticks = 0
        self.rng = np.random.default_rng()
        self.ents = {}          # eid -> dict(fx, fy, fz, tx.., pos, inc, yaw, ground, block)
        self.opp = None
        self.health = 20.0
        self.last = None        # last reported (pos, yaw, pitch)
        self.pos_ticks = 0
        self.sent_sneak = False
        self.sent_block = False
        self.settle = 0         # ticks left before the hands move after the scene changed
        self.round_over = False  # a death message ended the fight; hands off until the reset teleport
        self.kb_flight = 0      # ticks since the server launched us; inputs stay forward-ish
        self.stats = dict(ticks=0, teleports=0, swings=0, attacks=0, opp_hurt=0, own_hurt=0, deaths=0)

    # --------------------------------------------------------------- inbound
    def _world(self, p):
        return p + self.origin

    def _teleport(self, x, y, z, yaw, pitch, rel=0):
        """NetHandlerPlayClient.handlePlayerPosLook: the body is put somewhere else and loses its motion on
        every axis the server gave absolutely. Sprint, ground and timers carry on, as they do in the client."""
        s, first = self.sim, not self.spawned
        old = s.pos[0, 0].copy()
        if first:      # a new player entity (login or respawn) starts from scratch
            s.reset(np.ones(s.n, bool), dist=4.0, lat=0)
            s.health[0, 0] = self.health
            s.on_ground[0, 0] = False   # a new Entity is not on the ground until its first move lands it
            self.last = None
        s.pos[0, 0] = np.array([x, y, z]) - self.origin
        s.pos[0, 1] = self.park
        s.yaw[0, 0], s.pitch[0, 0] = yaw, np.clip(pitch, -90.0, 90.0)
        for ax in range(3):
            if not rel >> ax & 1:
                s.mot[0, 0, ax] = 0.0
        self.conn.send(0x06, struct.pack(">dddff?", x, y, z, yaw, pitch, False))
        self.spawned = True
        self.stats["teleports"] += 1
        if not first:
            # A teleport while alive: the referee starting the next round. The respawn teleport
            # (first) must not clear it, or both players brawl at spawn before the reset.
            self.round_over = False
        if first or np.abs(s.pos[0, 0] - old)[[0, 2]].max() > SCENE_JUMP:
            # Moved somewhere else entirely (a new round), not nudged: the fight starts over.
            s.t[:] = 0
            s.hits[:] = 0
            self.env.hurt[:] = 0
            self.env.opp_hurt[:] = 0
            self.env.run[:] = 0
            self.env.opp_run[:] = 0
            self.env.reset_motor(np.ones(s.n, bool))
            self._lost()

    def _lost(self):
        """The scene just changed under the player: what was seen before says nothing about now,
        and a person takes a moment to find the opponent again before doing anything."""
        self.seen.clear()
        self.settle = self.env.hm.reaction + SETTLE_TICKS

    def _ent(self, eid):
        return self.ents.get(eid)

    def _target(self, e, yaw=None, ground=None, keep=False):
        # EntityOtherPlayerMP.setPositionAndRotation2: glide to the new server position over 3 ticks.
        e["tgt"] = e["pos"].copy() if keep else np.array(e["f"]) / 32.0
        e["inc"] = 3
        if yaw is not None:
            e["tyaw"] = yaw * 360.0 / 256.0
        if ground is not None:
            e["ground"] = ground

    def _meta_flags(self, r):
        """Byte at metadata index 0 (entity flags) wherever it sits in the list, else None."""
        flags = None
        while r.i < len(r.d):
            head = r.take("B")
            if head == 0x7F:
                break
            kind, index = head >> 5, head & 0x1F
            if kind == 0:
                v = r.take("b")
                if index == 0:
                    flags = v
            elif kind == 4:
                r.string()
            elif kind == 5:
                if r.take("h") >= 0:   # an item stack: id, count, damage, then NBT we cannot skip
                    break
            else:
                r.take({1: "h", 2: "i", 3: "f", 6: "iii", 7: "fff"}[kind])
        return flags

    def handle(self, pid, r):
        if pid == 0x00:
            self.conn.send(0x00, varint(r.varint()))
        elif pid == 0x01:
            self.eid = r.take("i")
            # What a vanilla client announces on joining: its brand and its options.
            self.conn.send(0x17, string("MC|Brand") + string(BRAND))
            self.conn.send(0x15, string(LOCALE) + struct.pack(">bb?B", VIEW_DISTANCE, 0, True, SKIN_PARTS))
        elif pid == 0x32:
            # Window transaction: vanilla sends back every one the server did not accept.
            window, action, accepted = r.take("bh?")
            if not accepted:
                self.log("transaction", self.stats["ticks"], action)
                self.conn.send(0x0F, struct.pack(">bh?", window, action, True))
        elif pid == 0x02:
            # Chat. Death messages end the round: after them both players are corpses or respawning,
            # and the referee is about to move everyone. A winner who keeps brawling at spawn eats
            # knockback into the reset teleport, which no anti-cheat can reconcile. Humans disengage.
            try:
                chat = r.string()
            except Exception:
                chat = ""
            if '"translate":"death.' in chat or "slain" in chat or "death" in chat.lower():
                self.round_over = True
                self.round_over_t = self.stats["ticks"]
            # the trailing position byte is of no use
        elif pid == 0x06:
            hp = r.take("f")
            food = r.varint()
            self.sim.fed[0, 0] = food > 6
            self.health = hp
            self.sim.health[0, 0] = max(hp, 0.0)
            if hp <= 0:
                self.stats["deaths"] += 1
                self.round_over = True
                self.round_over_t = self.stats["ticks"]
                if self.spawned and not self.respawn_in:
                    # GuiGameOver enables its respawn button after 20 ticks; then a hand has to click it.
                    self.respawn_in = RESPAWN_BUTTON_TICKS + int(self.rng.integers(*RESPAWN_CLICK_TICKS))
                    self.dead_ticks = 0
        elif pid == 0x08:
            x, y, z, yaw, pitch, flags = r.take("dddffb")
            w = self._world(self.sim.pos[0, 0])
            x, y, z = (x + w[0] if flags & 1 else x), (y + w[1] if flags & 2 else y), (z + w[2] if flags & 4 else z)
            yaw = yaw + float(self.sim.yaw[0, 0]) if flags & 8 else yaw
            pitch = pitch + float(self.sim.pitch[0, 0]) if flags & 16 else pitch
            self.log("teleport", self.name, self.stats["ticks"], "sim", np.round(w, 3).tolist(), "server",
                     [round(float(x), 3), round(float(y), 3), round(float(z), 3)], "mot", np.round(self.sim.mot[0, 0], 3).tolist(),
                     "ground", bool(self.sim.on_ground[0, 0]), "sneak", self.sent_sneak, "hp", self.health)
            self._teleport(x, y, z, yaw, pitch, flags)
        elif pid == 0x0C:
            eid = r.varint()
            r.take("QQ")
            fx, fy, fz, yaw, _pitch, _item = r.take("iiibbh")
            flags = self._meta_flags(r)
            p = np.array([fx, fy, fz]) / 32.0
            self.ents[eid] = dict(f=[fx, fy, fz], pos=p.copy(), prev=p.copy(), inc=0, yaw=yaw * 360.0 / 256.0,
                                  tyaw=yaw * 360.0 / 256.0, ground=True, block=bool((flags or 0) & 0x10))
            self.opp = eid
            self.log("spawn", self.stats["ticks"], eid, np.round(p, 2).tolist())
            self._lost()
        elif pid == 0x12:
            eid = r.varint()
            if eid == self.eid:
                vel = np.array(r.take("hhh")) / 8000.0
                self.log("vel", self.stats["ticks"], np.round(vel, 5).tolist(), "before", np.round(self.sim.mot[0, 0], 5).tolist())
                self.sim.mot[0, 0] = vel
                if abs(vel[1]) > 0.2:
                    self.kb_flight = 8
        elif pid == 0x13:
            for _ in range(r.varint()):
                eid = r.varint()
                self.log("destroy", self.stats["ticks"], eid)
                self.ents.pop(eid, None)
                if eid == self.opp:
                    self.opp = None
        elif pid in (0x15, 0x17):
            e = self._ent(r.varint())
            if e:
                d = r.take("bbb")
                e["f"] = [a + b for a, b in zip(e["f"], d)]
                yaw = r.take("bb")[0] if pid == 0x17 else None
                self._target(e, yaw, r.take("?"))
        elif pid == 0x16:
            e = self._ent(r.varint())
            if e:
                yaw, _ = r.take("bb")
                self._target(e, yaw, r.take("?"))
        elif pid == 0x14:
            e = self._ent(r.varint())
            if e:
                self._target(e)
        elif pid == 0x0B:
            # Animation: the opponent's arm swing is the telegraph every trained reaction reads.
            # Without this the swing-memory observation columns are dead zero in live play.
            eid, anim = r.varint(), r.take("B")
            if eid == self.opp and anim == 0:
                self.opp_swing_pending = True
                self.stats["opp_sw_seen"] = self.stats.get("opp_sw_seen", 0) + 1
        elif pid == 0x18:
            e = self._ent(r.varint())
            if e:
                fx, fy, fz, yaw, _p, g = r.take("iiibb?")
                if e is self.ents.get(self.opp) and max(abs(a - b) for a, b in zip(e["f"], (fx, fy, fz))) > JUMP_FP:
                    self._lost()   # moved by command, not on foot
                e["f"] = [fx, fy, fz]
                # NetHandlerPlayClient.handleEntityTeleport ignores a teleport within the packet's rounding.
                d = np.abs(e["pos"] - np.array(e["f"]) / 32.0)
                self._target(e, yaw, g, keep=bool(d[0] < 0.03125 and d[1] < 0.015625 and d[2] < 0.03125))
        elif pid == 0x1A:
            eid, status = r.take("ib")
            if status == 2 and eid == self.opp:
                self.env.opp_hurt[0, 0] = HURT_TICKS
                self.env.note_hits(np.array([[True, False]]), np.array([[False, False]]))
                self.stats["opp_hurt"] += 1
                if self.on_hit:
                    self.on_hit(0)
            elif status == 2 and eid == self.eid:
                # The hurt animation, not a health drop: boxing hits do no damage.
                self.env.hurt[0, 0] = HURT_TICKS
                self.env.note_hits(np.array([[False, False]]), np.array([[True, False]]))
                self.stats["own_hurt"] += 1
                if self.on_hit:
                    self.on_hit(1)
        elif pid == 0x1C:
            eid = r.varint()
            e = self._ent(eid)
            flags = self._meta_flags(r)
            if e and flags is not None:
                e["block"] = bool(flags & 0x10)
            elif eid == self.eid and flags is not None:
                # The server's copy of our own flags overwrites the client's: this is how the sprint the
                # server cancelled on a hit reaches the client (DataWatcher.updateWatchedObjectsFromList).
                self.log("selfmeta", self.stats["ticks"], flags)
                self.sim.sprint[0, 0] = bool(flags & 0x08)
        elif pid == 0x20:
            # Entity properties. A movement-speed snapshot replaces all of its modifiers;
            # Paper sends these for the sprint modifier, and a vanilla client applies them.
            eid = r.varint()
            for _ in range(r.take("i")):
                name = r.string()
                r.take("d")
                sprint_mod = False
                for _ in range(r.varint()):
                    uuid, _amount, op = r.take("16sdb")
                    sprint_mod |= uuid == SPRINT_MODIFIER_UUID and op == 2
                if eid == self.eid and name in ("generic.movementSpeed", "generic.movement_speed"):
                    self.sim.sprint_attr[0, 0] = sprint_mod
                    self.log("selfattr", self.stats["ticks"], sprint_mod)
        elif pid == 0x40:
            raise ConnectionError("disconnected: " + r.string())
        else:
            self._other(pid, r)

    def _other(self, pid, r):
        """Packets this kind of player has no use for."""

    def _interpolate(self):
        for e in self.ents.values():
            e["prev"] = e["pos"].copy()
            if e["inc"] > 0:
                e["pos"] += (e["tgt"] - e["pos"]) / e["inc"]
                dy = (e["tyaw"] - e["yaw"] + 180.0) % 360.0 - 180.0
                e["yaw"] += dy / e["inc"]
                e["inc"] -= 1

    # -------------------------------------------------------------- outbound
    def _send_movement(self):
        s = self.sim
        w = self._world(s.pos[0, 0])
        yaw, pitch, g = float(s.yaw[0, 0]), float(s.pitch[0, 0]), bool(s.on_ground[0, 0])
        moved = self.last is None or ((w - self.last[0]) ** 2).sum() > 9.0e-4 or self.pos_ticks >= 20
        turned = self.last is None or yaw != self.last[1] or pitch != self.last[2]
        if moved and turned:
            self.conn.send(0x06, struct.pack(">dddff?", *w, yaw, pitch, g))
        elif moved:
            self.conn.send(0x04, struct.pack(">ddd?", *w, g))
        elif turned:
            self.conn.send(0x05, struct.pack(">ff?", yaw, pitch, g))
        else:
            self.conn.send(0x03, struct.pack(">?", g))
        # EntityPlayerSP.onUpdateWalkingPlayer counts after it has decided, so the reminder comes on the 21st tick.
        self.pos_ticks = 0 if moved else self.pos_ticks + 1
        self.last = (w.copy() if moved else self.last[0], yaw, pitch)

    def pump(self):
        for pid, r in self.conn.poll():
            self.handle(pid, r)

    def tick(self):
        self.pump()
        if not self.spawned or self.eid is None:
            self._interpolate()
            return
        if self.respawn_in > 0:
            self.respawn_in -= 1
            if self.respawn_in == 0:
                self.spawned = False              # the next position is a new player entity
                self.conn.send(0x16, varint(0))   # respawn
                self._interpolate()
                return
            self.dead_ticks += 1
            if self.dead_ticks > DEATH_TICKS:
                # EntityLivingBase.onDeathUpdate removes the body; a removed entity is not ticked and sends nothing.
                self._interpolate()
                return
        s, st = self.sim, self.stats
        was_sprint = bool(s.sent_sprint[0, 0])
        inputs, extra = self._decide()
        if self.on_inputs:
            self.on_inputs(inputs)
        # The crosshair ray this tick is cast from: after the mouse moves, before the body does.
        self.aim_eye = s.pos[0, 0] + np.array([0.0, 1.54 if inputs[4][0, 0] else 1.62, 0.0])
        s.step(*inputs, **extra)
        self.aim_dir = s._look()[0, 0]
        s.pos[0, 1] = self.park
        # Same packet order as Minecraft.runTick: clicks, then item use, then movement.
        self._click_packets()
        self._use_packets()
        sprint = bool(s.sprint[0, 0])
        if sprint != was_sprint:
            self.log("sprintpkt", self.stats["ticks"], sprint, "attr", bool(s.sprint_attr[0, 0]))
            self.conn.send(0x0B, varint(self.eid) + varint(3 if sprint else 4) + varint(0))
        sneak = bool(inputs[4][0, 0])   # what the hand actually pressed, not what the policy asked for
        if sneak != self.sent_sneak:
            self.conn.send(0x0B, varint(self.eid) + varint(0 if sneak else 1) + varint(0))
            self.sent_sneak = sneak
        self._send_movement()
        # World.updateEntities moves the other players after this tick's clicks were resolved against
        # where they stood on screen.
        self._interpolate()
        st["ticks"] += 1

    def _decide(self):
        """What the hands do this tick: the simulator's inputs and any extra keyword inputs."""
        env, s = self.env, self.sim
        if self.round_over and self.stats["ticks"] - getattr(self, "round_over_t", 0) > 300:
            self.round_over = False   # safety: never freeze forever
        e = self.ents.get(self.opp)
        if e:
            env.live = dict(pos=e["pos"] - self.origin, prev=e["prev"] - self.origin, yaw=e["yaw"],
                            ground=e["ground"], block=e["block"])
        else:
            env.live = dict(pos=FAR.copy(), prev=FAR.copy(), yaw=0.0, ground=True, block=False)
        s.seen_override[0, 0] = env.live["pos"]      # the game still hit-tests what is on screen now
        self.seen.append(env.live)
        env.live = self.seen[max(len(self.seen) - 1 - env.hm.reaction, 0)]   # the policy perceives it late
        s.seen_override[0, 1] = s.pos[0, 0]
        s.done[:] = False
        # The policy reads the round clock but only ever trained on fights of about 20 s, and plays
        # worse the later it reads. A live round has no time limit, so the clock is held early.
        # Stepping back by whole ring lengths leaves every history index where it was.
        if s.t[0] >= CLOCK_HOLD:
            s.t[:] -= CLOCK_BACK
        env.hurt = np.maximum(env.hurt, 0)
        if getattr(self, "opp_swing_pending", False):
            s.ev["swing"][0, 1] = True   # fed into sw_mem by _remember: the live eye opens
            self.opp_swing_pending = False
        env._geom()
        env._remember()
        with torch.no_grad():
            a = self.policy.act(torch.from_numpy(env.obs()[0, :1]))[0][0].numpy()
        act = np.zeros((1, 2, 9), np.int64)
        if e is None or self.settle > 0 or self.respawn_in > 0 or self.round_over:   # isMovementBlocked: a dead body takes no input
            a = REST   # nobody to fight, round over, or still finding them: hands off
        self.settle = max(self.settle - 1, 0)
        act[0, 0] = a
        act[0, 1] = REST
        inputs = env.motor(act)
        env.hurt = np.maximum(env.hurt - 1, 0)
        env.opp_hurt = np.maximum(env.opp_hurt - 1, 0)
        # MC-69459: the server can leave the sprint flag on while removing the speed
        # attribute. If a hit both slows us and lets the held sprint key restore that
        # attribute silently, Grim only sees the old stop state. Spend one tick not
        # re-sprinting so the client sends the real stop/start pair instead.
        return inputs, {"hit_sprint_gap": s.sprint & ~s.sprint_attr}

    def _click_packets(self):
        s, st = self.sim, self.stats
        if s.ev["swing"][0, 0]:
            self.conn.send(0x0A)
            st["swings"] += 1
            if s.ev["c_hit"][0, 0] and self.opp is not None:
                self.conn.send(0x02, varint(self.opp) + varint(1))
                st["attacks"] += 1
                self.log("attack", st["ticks"], "eye", np.round(self.aim_eye, 4).tolist(), "yaw", round(float(s.yaw[0, 0]), 3),
                         "pitch", round(float(s.pitch[0, 0]), 3), "ent", np.round(s.seen_override[0, 0], 4).tolist(),
                         "reach", round(float(s.aim_t[0, 0]), 4), "t", round(time.time() % 3600, 2))

    def _use_packets(self):
        s = self.sim
        block = bool(s.using[0, 0])
        if s.ev["rclick"][0, 0] and s.ev["aim_ent"][0, 0] and self.opp is not None:
            # Minecraft.rightClickMouse with the crosshair on a player: interact-at, interact, then use.
            at = self.aim_eye + self.aim_dir * float(s.aim_t[0, 0]) - s.seen_override[0, 0]
            self.conn.send(0x02, varint(self.opp) + varint(2) + struct.pack(">fff", *at))
            self.conn.send(0x02, varint(self.opp) + varint(0))
        if block != self.sent_block:
            if block:
                self.conn.send(0x08, struct.pack(">qB", -1, 255) + SWORD_SLOT + b"\x00\x00\x00")
            else:
                self.conn.send(0x07, struct.pack(">bqb", 5, 0, 0))
            self.sent_block = block

    def run(self, seconds=None, stop=lambda: False):
        nxt, end = time.perf_counter(), None if seconds is None else time.time() + seconds
        while not stop() and (end is None or time.time() < end):
            self.tick()
            nxt += TICK
            # Vanilla runs queued network tasks on render frames, not once per game tick. Keep
            # answering transactions and applying server state through the 50 ms tick instead of
            # quantizing packet receipt to movement boundaries.
            while (delay := nxt - time.perf_counter()) > 0:
                time.sleep(min(0.0125, delay))
            if delay <= 0:
                nxt = time.perf_counter()   # fell behind; do not burst to catch up
        self.conn.close()
        return self.stats


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Join an offline-mode 1.8.9 server and fight the nearest player.")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=25565)
    ap.add_argument("--name", default="Agent")
    ap.add_argument("--arena", type=float, nargs=3, default=(0.0, 4.0, 0.0), metavar=("X", "Y", "Z"),
                    help="arena centre and floor height (feet); the agent assumes flat ground and walls 8 blocks out")
    a = ap.parse_args()
    print(LiveAgent(a.host, a.port, a.name, a.checkpoint, arena=tuple(a.arena)).run())


if __name__ == "__main__":
    main()

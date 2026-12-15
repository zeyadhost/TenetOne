"""Turn a recording of human play into what the policy would have seen and done each tick.

The recording holds positions and packets, not key presses. The keys are recovered by
running the client simulator forward with every possible key combination and keeping the
one that reproduces the position the player's client reported next. Ticks where nothing
reproduces it (lag spikes, anything the simulator does not model) are marked invalid and
the simulator is put back on the recorded position.

    python -m mcpvp.il.replay recordings/*.jsonl --out data/human.npz
"""
from __future__ import annotations

import argparse
import itertools
import struct

import numpy as np

from mcpvp.live.agent import FAR, LiveAgent
from mcpvp.live.protocol import Reader
from mcpvp.live.record import load
from mcpvp.rl.env import PITCH_BINS, YAW_BINS, HumanCfg
from mcpvp.sim.duel import Rules

# forward, strafe, jump key, sprint key
CANDIDATES = np.array(list(itertools.product((-1, 0, 1), (-1, 0, 1), (0, 1), (0, 1))), np.int64)
MATCH_TOL = 1.0e-3        # blocks; a reproduced tick lands far inside this
SILENT_MOVE = 0.03        # the client reports no position while it has moved less than this
STATE_PENALTY = 1.0       # added to a candidate whose sprint state contradicts the packets
TIE = 1.0e-7              # candidates this close are equally good; prefer keeping keys held
MOVE_PACKETS = (0x03, 0x04, 0x05, 0x06)


class _NoSocket:
    def send(self, *a):
        pass

    def close(self):
        pass


def _nearest(bins, v):
    return int(np.abs(bins - v).argmin())


class Replay(LiveAgent):
    """The recorded player's client, re-run tick by tick from their packets."""

    def __init__(self, head, human=None):
        if head.get("mode") == "boxing":
            rules = Rules(open=True, damage_enabled=False, max_ticks=2400)
        elif head.get("source") == "client-java-agent":
            # Real-server recordings have no referee arena; keep world coordinates and use the
            # unrestricted flat-ground approximation until a terrain-aware converter exists.
            rules = Rules(open=True, damage_enabled=True, max_ticks=10**9)
        else:
            rules = None
        super().__init__(None, 0, head["name"], None, arena=head.get("arena", (0.0, 0.0, 0.0)),
                         rules=rules, conn=_NoSocket(), n=len(CANDIDATES), human=human or HumanCfg())
        if float(head.get("half", self.rules.platform_half)) != self.rules.platform_half:
            raise ValueError("recording was made in a different arena size than the simulator rules")
        self.sneak = self.block = self.sprint = False
        self.keys = np.array([0, 0, 0, 0])
        self.confirm = False            # the next full movement packet answers a server teleport
        self.sent = None                # last position the client reported, arena frame
        self.rows = []

    def _spread(self, src=0):
        """Copy one simulator slot's whole state over all of them."""
        for v in list(vars(self.sim).values()) + [self.env.hurt, self.env.opp_hurt]:
            if isinstance(v, np.ndarray) and v.shape[:1] == (self.sim.n,):
                v[:] = v[src]

    def server(self, pid, payload):
        if pid == 0x08:
            self.confirm = True
            self.sent = None
        self.handle(pid, Reader(payload))

    def client_tick(self, t, rnd, tick, pid, payload):
        """`tick`: this tick's click and key-state packets; (pid, payload): its movement packet."""
        if pid == 0x06 and self.confirm:
            self.confirm = False        # the reply to a teleport is not a game tick
            return
        for k, v in tick.items():
            setattr(self, k, v) if k in ("sneak", "block", "sprint") else None
        self._interpolate()
        if not self.spawned or self.eid is None:
            return
        env, s, n = self.env, self.sim, self.sim.n
        r = Reader(payload)
        pos = np.array(r.take("ddd")) - self.origin if pid in (0x04, 0x06) else None
        yaw, pitch = r.take("ff") if pid in (0x05, 0x06) else (float(s.yaw[0, 0]), float(s.pitch[0, 0]))
        ground = r.take("?")

        # --- what the player could see, as LiveAgent.tick builds it
        e = self.ents.get(self.opp)
        env.live = (dict(pos=e["pos"] - self.origin, prev=e["prev"] - self.origin, yaw=e["yaw"],
                         ground=e["ground"], block=e["block"]) if e
                    else dict(pos=FAR.copy(), prev=FAR.copy(), yaw=0.0, ground=True, block=False))
        self._spread()
        s.seen_override[:, 0] = env.live["pos"]
        self.seen.append(env.live)
        env.live = self.seen[max(len(self.seen) - 1 - env.hm.reaction, 0)]
        s.seen_override[:, 1] = s.pos[:, 0]
        s.done[:] = False
        s.t[:] = np.minimum(s.t, self.rules.max_ticks - 1)
        env._geom()
        obs = env.obs()[0, 0].copy()

        # --- try every key combination for this tick
        turn = np.array([(yaw - float(s.yaw[0, 0]) + 180.0) % 360.0 - 180.0, pitch - float(s.pitch[0, 0])])
        s.yaw[:, 0], s.pitch[:, 0] = yaw, pitch      # exact recorded angles, so no float drift
        col = lambda v, rest: np.stack([v, np.full(n, rest, np.asarray(v).dtype)], 1)
        flag = lambda b: col(np.full(n, bool(b)), False)
        zero = np.zeros((n, 2), np.float32)
        s.step(col(CANDIDATES[:, 0], 0), col(CANDIDATES[:, 1], 0), col(CANDIDATES[:, 2] == 1, False),
               col(CANDIDATES[:, 3] == 1, False), flag(self.sneak), flag(tick.get("swing", False)),
               flag(self.block), zero, zero)
        if pos is not None:
            err = np.abs(s.pos[:, 0] - pos).max(1)
            tol = MATCH_TOL
        else:
            ref = self.sent if self.sent is not None else s.pos[0, 0]
            err = np.maximum(np.linalg.norm(s.pos[:, 0] - ref, axis=1) - SILENT_MOVE, 0.0)
            tol = MATCH_TOL
        err = err + STATE_PENALTY * (s.sprint[:, 0] != self.sprint)
        close = np.flatnonzero(err <= err.min() + TIE)
        best = int(close[(CANDIDATES[close] != self.keys).sum(1).argmin()])
        valid = bool(err[best] < tol)
        # A key whose flip changes nothing (jump held in the air, sprint while already
        # sprinting) cannot be read from the recording, so it is not a label for that tick.
        known = np.ones(9, bool)
        for k in range(4):
            flip = np.flatnonzero((CANDIDATES != CANDIDATES[best]).sum(1) == 1)
            flip = flip[CANDIDATES[flip, k] != CANDIDATES[best, k]]
            known[k] = not (err[flip] <= err[best] + TIE).any()
        self._spread(best)
        if pos is not None:
            self.sent = pos.copy()
            if not valid:               # put the simulator back on what really happened
                s.pos[:, 0] = pos
                s.on_ground[:, 0] = ground
        s.sprint[:, 0] = self.sprint
        s.sprint_attr[:, 0] = self.sprint   # this constraint comes from the client sprint packet, not metadata
        s.pos[:, 1] = FAR
        env.hurt = np.maximum(env.hurt - 1, 0)
        env.opp_hurt = np.maximum(env.opp_hurt - 1, 0)

        # --- the label: what a policy would have had to output to make this tick
        self.keys = CANDIDATES[best]
        lag = env.hm.mouse_lag
        want = env.turn[0, 0] + (turn - env.turn[0, 0]) / lag
        swing = bool(tick.get("swing", False))
        act = (self.keys[0] + 1, self.keys[1] + 1, self.keys[2], self.keys[3], int(self.sneak), int(swing),
               int(self.block), _nearest(YAW_BINS, want[0]), _nearest(PITCH_BINS, want[1]))
        env.turn[:, 0] = turn
        env.click_wait[:, 0] = env.hm.click_gap[0] if swing else np.maximum(env.click_wait[:, 0] - 1, 0)
        env.sneaking[:, 0] = self.sneak
        self.rows.append((obs, act, valid, rnd, t, float(err[best]), bool(tick.get("attack", False)), known))


def decode(path, human=None):
    """One recording -> dict of per-tick arrays (obs, act, valid, round, t, err, attack, known)."""
    head, events = load(path)
    rp = Replay(head, human)
    rnd, tick = -1, {}
    for e in events:
        if "mark" in e:
            rnd = e["round"] if e["mark"] == "round_start" else -1
            continue
        pid, p = e["id"], e["p"]
        if e["d"] == "s":
            rp.server(pid, p)
        elif pid in MOVE_PACKETS:
            rp.client_tick(e["t"], rnd, tick, pid, p)
            tick = {}
        elif pid == 0x0A:
            tick["swing"] = True
        elif pid == 0x02:
            r = Reader(p)
            r.varint()
            tick["attack"] = tick.get("attack", False) or r.varint() == 1
        elif pid == 0x08:
            # position -1 with face 255 is "use the held item": the sword block starts
            tick["block"] = struct.unpack_from(">qB", p)[1] == 255 or rp.block
        elif pid == 0x07:
            tick["block"] = False if p[0] == 5 else tick.get("block", rp.block)
        elif pid == 0x0B:
            r = Reader(p)
            r.varint()
            action = r.varint()
            if action in (0, 1):
                tick["sneak"] = action == 0
            elif action in (3, 4):
                tick["sprint"] = action == 3
    cols = list(zip(*rp.rows)) if rp.rows else [[]] * 8
    return dict(obs=np.array(cols[0], np.float32).reshape(len(rp.rows), -1), act=np.array(cols[1], np.int64).reshape(len(rp.rows), -1),
                valid=np.array(cols[2], bool), round=np.array(cols[3], np.int32), t=np.array(cols[4], np.float64),
                err=np.array(cols[5], np.float64), attack=np.array(cols[6], bool),
                known=np.array(cols[7], bool).reshape(len(rp.rows), 9), name=head["name"])


def summarize(d):
    k = d["round"] >= 0
    n = int(k.sum())
    if not n:
        return dict(ticks=0)
    a = d["act"][k]
    return dict(ticks=n, minutes=round(n / 1200.0, 2), reproduced=round(float(d["valid"][k].mean()), 4),
                clicks_per_s=round(float(a[:, 5].mean() * 20.0), 2), hits_per_s=round(float(d["attack"][k].mean() * 20.0), 2),
                sprint_frac=round(float(a[:, 3].mean()), 3), jump_frac=round(float(a[:, 2].mean()), 3),
                sneak_frac=round(float(a[:, 4].mean()), 3), block_frac=round(float(a[:, 6].mean()), 3),
                strafe_frac=round(float((a[:, 1] != 1).mean()), 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("recordings", nargs="+")
    ap.add_argument("--out", required=True, help=".npz to write the combined dataset to")
    a = ap.parse_args()
    parts = []
    for i, path in enumerate(a.recordings):
        d = decode(path)
        print(path, summarize(d), flush=True)
        d["session"] = np.full(len(d["valid"]), i, np.int32)
        parts.append(d)
    keys = ("obs", "act", "valid", "round", "t", "err", "attack", "known", "session")
    np.savez_compressed(a.out, **{k: np.concatenate([p[k] for p in parts]) for k in keys})
    print("wrote", a.out)


if __name__ == "__main__":
    main()

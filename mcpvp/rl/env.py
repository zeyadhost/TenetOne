"""Observation, action and reward layer over DuelSim.

Observations contain only what a player can read off the screen: own state, and the
opponent as rendered on the own client (delayed by both latencies plus interpolation).
Opponent health, server-side flags and undelayed positions are never exposed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mcpvp.sim.duel import HIST, DuelSim, Rules

# Mouse movement per tick in degrees. Asymmetric-free, fine near zero for tracking,
# coarse at the ends for flicks. 45 deg/tick is 900 deg/s, within fast human flicks.
YAW_BINS = np.array([-45, -20, -10, -5, -2, -0.5, 0, 0.5, 2, 5, 10, 20, 45], np.float32)
PITCH_BINS = np.array([-20, -8, -3, -1, 0, 1, 3, 8, 20], np.float32)
# forward, strafe, jump, sprint, sneak, attack, use, yaw, pitch
ACTION_DIMS = (3, 3, 2, 2, 2, 2, 2, len(YAW_BINS), len(PITCH_BINS))
OBS_DIM = 69
MEM = 5  # ticks of the opponent's perceived motion kept in mind

# Median forward speed after landing a clean hit in the owner's boxing recording, blocks/s
# by ticks since that hit. He keeps moving forward and accelerates back into reach.
# Used only as a soft style prior; the policy still chooses how closely to match it.
HITMOVE_TARGET = np.array([1.98, 2.86, 3.12, 3.35, 3.57, 3.71, 3.79,
                           3.87, 3.96, 3.97, 4.01, 3.99, 3.94])

KEY_AXES = [0, 1, 2, 3]             # forward, strafe, jump, sprint
KEY_REST = [1, 1, 0, 0]             # their values with no key held

POS_SCALE = 1.0 / 8.0
VEL_SCALE = 3.0
HURT_TICKS = 10


@dataclass
class RewardCfg:
    win: float = 1.0
    damage: float = 1.0        # per full health bar of damage difference
    approach: float = 0.02     # per block closed while out of reach (potential based)
    aim: float = 0.002         # per tick, scaled by how centred the opponent is
    hit: float = 0.05          # per hit of difference when damage is off (boxing, sumo)
    combo: float = 0.0         # per landed hit, times hits already in the run (capped at COMBO_CAP)
    # Per swing whose client-side raycast connects. One timed click per hit wins in the
    # simulator but looks nothing like a person in a fight; people keep clicking through
    # hurt immunity and small timing errors. Air misses are not paid for here: they already
    # cost the 10-tick Minecraft miss delay.
    swing: float = 0.0
    # Per swing whose client-side raycast missed the entity (usually negative). The miss
    # delay is the real cost; this shaping just makes the cost visible faster in training.
    air: float = 0.0
    hitmove: float = 0.0        # per tick, scaled by closeness to the measured post-hit forward-recovery curve
    chain: float = 0.0          # per landed hit, scaled down as the gap since the previous hit grows
    reachuse: float = 0.0       # per landed hit, times hit distance over own reach: max-range hits pay most
    kb: float = 0.0             # per landed hit, times the horizontal knockback speed imparted
    strafe: float = 0.0         # per tick in close combat, times lateral speed clipped at the measured human strafe magnitude
    tradepen: float = 0.0       # extra penalty per hit TAKEN, not mirrored: trades become net-negative, only clean hits pay
    punish: float = 0.0         # per landed hit in the punish window (2-8 ticks after an opponent swing): hit-selecting scaffold
    # Deprecated no-op kept so checkpoints whose stored configs predate hitmove still load.
    wtap: float = 0.0


@dataclass
class EdgeCfg:
    """Unfair advantages for training-only sparring opponents (side 1), never the learner.

    The learner keeps the normal rules and has to win on spacing and timing anyway.
    """
    share: float = 0.0           # share of non-learning opponents that get an edge
    reach: tuple = (0.25, 1.5)   # extra attack reach in blocks, drawn per fight
    # Chance a scripted opponent with an edge also loses the hand and eye limits. Snapshots
    # never do: a policy trained with a hand plays worse without one.
    raw_share: float = 0.5


EDGE_REACH, EDGE_RAW = 1, 2   # values of DuelEnv.edge_on


COMBO_CAP = 4     # run length past which a further hit earns no larger combo bonus
RUN_SCALE = 5.0   # hits in a row at which the combo-count observations saturate


@dataclass
class HumanCfg:
    """Limits of a human hand and eye, applied between the policy's choices and the game.

    The policy still chooses every key and mouse movement; this layer only makes the choices
    pass through a hand (inertia, noise, finite click rate) and an eye (reaction delay), and
    prices restless input so that twitching is never free.
    """
    mouse_lag: float = 0.5       # share of the gap to the wanted turn rate closed each tick
    mouse_noise: float = 0.05    # std of the turn-rate error, as a fraction of the turn rate
    # Chance that a hand already clicking clicks once more when the policy stops: people click
    # in bursts and cannot cut one off on the exact tick, so some swings land on air.
    click_persist: float = 0.0
    click_gap: tuple = (1, 2)    # idle ticks after a click, drawn per click: 6.7 to 10 clicks/s
    # Optional weights for gaps of 0,1,2,... idle ticks. High jitter-clicking is mostly
    # zero-tick gaps with irregular one-to-three-tick micro-pauses, not a fixed metronome.
    click_gap_weights: tuple | None = None
    key_jitter: float = 0.25     # chance a key press or release lands one tick (50 ms) late
    reaction: int = 3            # extra ticks before the opponent's motion is perceived (150 ms)
    jerk_cost: float = 1.0e-4    # per degree/tick of change in turn rate
    key_cost: float = 2.0e-3     # per movement, jump or sprint key changing state
    # Knockback stuns the hand, not the camera: for a few ticks after taking a hit the
    # mouse corrects slower and noisier, the way a real hand cannot track while flying.
    kb_stun_ticks: int = 0       # ticks of degraded mouse control after taking kb (0 = off)
    kb_stun_lag: float = 0.45    # mouse_lag multiplier while stunned
    kb_stun_noise: float = 4.0   # mouse_noise multiplier while stunned
    sneak_cost: float = 1.0e-2   # per sneak press or release
    block_cost: float = 1.0e-2   # per sword-block press or release (right mouse button)
    block_hold_cost: float = 0.0  # per tick the block is held: blockhitting is never free
    gaze_cost: float = 1.0e-3    # per tick spent looking well above or below the opponent
    gaze_slack: float = 10.0     # degrees of vertical aim error that cost nothing
    gaze_full: float = 30.0      # degrees past the slack at which the full gaze cost applies


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def hitmove_shape(age, forward_speed):
    """Soft similarity to the measured post-hit forward-speed curve, in [0,1]."""
    valid = (age >= 0) & (age < len(HITMOVE_TARGET))
    aa = np.clip(age, 0, len(HITMOVE_TARGET) - 1)
    err = np.abs(forward_speed - HITMOVE_TARGET[aa])
    return valid * np.clip(1.0 - err / 5.0, 0.0, 1.0)


def chain_shape(gap):
    """1 at the ten-tick fresh-hit floor, fading to zero by a twenty-tick gap."""
    return np.clip(1.0 - (gap - 10.0) / 10.0, 0.0, 1.0)


class DuelEnv:
    def __init__(self, n: int, rules: Rules, reward: RewardCfg | None = None, seed: int = 0,
                 start_dist=None, yaw_noise: float = 180.0, max_latency: int = 2, human: HumanCfg | None = None,
                 edge: EdgeCfg | None = None):
        self.n, self.rules, self.rw, self.hm = n, rules, reward or RewardCfg(), human or HumanCfg()
        self.edge = edge or EdgeCfg()
        self.edge_on = np.zeros(n, np.int8)               # edge for side 1 from its next fight on
        self.raw = np.zeros((n, 2), bool)                 # players without hand and eye limits
        self.run = np.zeros((n, 2), np.int32)             # hits landed since last being hit
        self.ov_mem = np.zeros((n, 2, MEM, 3))            # opponent's perceived step per tick, newest first
        self.sw_mem = np.zeros((n, 2, MEM))               # opponent swing events, newest first — the arm telegraph
        self.osw_hist = np.zeros((n, 2, 10), bool)           # raw opponent swing events, last 10 ticks, for punish-window reward
        self.opp_sw_age = np.zeros((n, 2), np.int32)        # ticks since the opponent last swung
        self.opp_run = np.zeros((n, 2), np.int32)         # hits taken since last landing one
        self.turn = np.zeros((n, 2, 2))                   # current yaw and pitch rate, degrees/tick
        self.click_wait = np.zeros((n, 2), np.int32)
        self.burst = np.zeros((n, 2), bool)               # clicked at the previous opportunity
        self.keys = np.zeros((n, 2, len(KEY_AXES)), np.int64)
        self.sneaking = np.zeros((n, 2), bool)
        self.blocking = np.zeros((n, 2), bool)           # right mouse button held
        self.motor_cost = np.zeros((n, 2))
        self.sim = DuelSim(n, rules, seed)
        self.rng = np.random.default_rng(seed + 1)
        self.start_dist, self.yaw_noise, self.max_latency = start_dist, yaw_noise, max_latency
        self.hurt = np.zeros((n, 2), np.int32)       # own red-flash timer
        self.kb_stun = np.zeros((n, 2), np.int32)    # ticks of degraded mouse control after kb
        self.opp_hurt = np.zeros((n, 2), np.int32)   # opponent red-flash timer as seen
        self.prev_dist = np.zeros((n, 2))
        self.last_hit = np.full((n, 2), -10**9, np.int64)
        self.ep_stats = {}
        self._reset(np.ones(n, bool))
        self._geom()
        self.prev_dist = self.dist.copy()

    def _reset(self, mask):
        k = int(mask.sum())
        if not k:
            return
        d = None if self.start_dist is None else self.rng.uniform(*self.start_dist, k)
        lat = self.rng.integers(0, self.max_latency + 1, (k, 2))
        self.sim.reset(mask, dist=d, lat=lat, yaw_noise=self.yaw_noise)
        self.hurt[mask] = 0
        self.opp_hurt[mask] = 0
        self.kb_stun[mask] = 0
        self.run[mask] = 0
        self.opp_run[mask] = 0
        self.last_hit[mask] = -10**9
        e = self.edge
        on = self.edge_on[mask]
        self.sim.reach[mask, 1] = self.rules.reach + np.where(on > 0, self.rng.uniform(*e.reach, k), 0.0)
        self.raw[mask, 1] = on == EDGE_RAW
        self.reset_motor(mask)

    def note_hits(self, gave, took):
        """Count hits in a row for each player; `gave`/`took` are (N,2) bool for this tick."""
        self.run = np.where(took, 0, self.run + gave)
        self.opp_run = np.where(gave, 0, self.opp_run + took)

    def reset_motor(self, mask):
        self.ov_mem[mask] = 0.0
        self.sw_mem[mask] = 0.0
        self.opp_sw_age[mask] = 99
        """Hands at rest: no turn in progress, no keys held, ready to click."""
        self.turn[mask] = 0.0
        self.click_wait[mask] = 0
        self.burst[mask] = False
        self.keys[mask] = KEY_REST
        self.sneaking[mask] = False
        self.blocking[mask] = False

    def motor(self, a):
        """Pass chosen actions (..., 9) through the hand model; returns DuelSim.step inputs."""
        h = self.hm
        want = np.stack([YAW_BINS[a[..., 7]], PITCH_BINS[a[..., 8]]], -1).astype(np.float64)
        raw = self.raw
        stunned = self.kb_stun > 0
        lag = h.mouse_lag * np.where(stunned, h.kb_stun_lag, 1.0)
        noise = h.mouse_noise * np.where(stunned, h.kb_stun_noise, 1.0)
        new = self.turn + np.where(raw, 1.0, lag)[..., None] * (want - self.turn)
        jerk = np.abs(new - self.turn).sum(-1)
        self.turn = new
        out = new * (1.0 + np.where(raw, 0.0, noise)[..., None] * self.rng.standard_normal(new.shape))
        ready = self.click_wait == 0
        carry = self.burst & ~raw & (self.rng.random(ready.shape) < h.click_persist)
        click = ((a[..., 5] == 1) | carry) & ready
        self.burst = np.where(ready, click, self.burst)
        if h.click_gap_weights is not None:
            weights = np.asarray(h.click_gap_weights, dtype=np.float64)
            weights = weights / weights.sum()
            gap = self.rng.choice(len(weights), size=click.shape, p=weights)
        else:
            gap = self.rng.integers(h.click_gap[0], h.click_gap[1] + 1, click.shape)
        gap = np.where(raw, 0, gap)
        self.click_wait = np.where(click, gap, np.maximum(self.click_wait - 1, 0))
        # Fingers are not metronomes: a change of key state sometimes lands a tick late.
        late = (self.rng.random(a.shape[:-1] + (len(KEY_AXES) + 2,)) < h.key_jitter) & ~raw[..., None]
        keys = np.where(late[..., :-2], self.keys, a[..., KEY_AXES])
        sneak = np.where(late[..., -2], self.sneaking, a[..., 4] == 1)
        use = np.where(late[..., -1], self.blocking, a[..., 6] == 1)
        self.motor_cost = (h.jerk_cost * jerk + h.key_cost * (keys != self.keys).sum(-1)
                           + h.sneak_cost * (sneak != self.sneaking) + h.block_cost * (use != self.blocking)
                           + h.block_hold_cost * use)
        self.keys, self.sneaking, self.blocking = keys.copy(), sneak, use
        return (keys[..., 0] - 1, keys[..., 1] - 1, keys[..., 2] == 1, keys[..., 3] == 1, sneak, click, use,
                out[..., 0].astype(np.float32), out[..., 1].astype(np.float32))

    def _seen(self, back=0):
        s = self.sim
        d = s.lat + s.lat[:, ::-1] + self.rules.entity_view_delay
        idx = ((s.t[:, None] - 1 - d - back - np.where(self.raw, 0, self.hm.reaction)) % HIST)[:, :, None]
        take = lambda a: np.take_along_axis(a[:, ::-1], idx, 2)[:, :, 0]
        pos = np.take_along_axis(s.h_pos[:, ::-1], idx[..., None], 2)[:, :, 0]
        return pos, take(s.h_yaw), take(s.h_ground), take(s.h_block)

    def _geom(self):
        s = self.sim
        self.opp, self.opp_yaw, self.opp_ground, self.opp_block = self._seen()
        self.opp_prev = self._seen(1)[0]
        rel = self.opp - s.pos
        self.rel = rel
        self.hdist = np.hypot(rel[..., 0], rel[..., 2])
        self.dist = np.sqrt((rel ** 2).sum(-1))
        self.want_yaw = np.degrees(np.arctan2(-rel[..., 0], rel[..., 2]))
        # Aim at chest height from the eye.
        self.want_pitch = -np.degrees(np.arctan2(rel[..., 1] + 1.0 - 1.62, np.maximum(self.hdist, 1e-6)))
        self.yaw_err = wrap(self.want_yaw - s.yaw)
        self.pitch_err = self.want_pitch - s.pitch
        # The eye pursues a moving target: where the opponent would be now if it kept the motion last
        # seen. Built only from the delayed view, so it is wrong for as long as a reaction takes
        # whenever the opponent changes direction.
        lead = np.where(self.raw, 0, self.hm.reaction)[..., None]
        self.lead_rel = rel + lead * np.clip(self.opp - self.opp_prev, -1.0, 1.0)
        lh = np.hypot(self.lead_rel[..., 0], self.lead_rel[..., 2])
        self.lead_dist = np.sqrt((self.lead_rel ** 2).sum(-1))
        self.lead_yaw_err = wrap(np.degrees(np.arctan2(-self.lead_rel[..., 0], self.lead_rel[..., 2])) - s.yaw)
        self.lead_pitch_err = -np.degrees(np.arctan2(self.lead_rel[..., 1] + 1.0 - 1.62, np.maximum(lh, 1e-6))) - s.pitch

    def _remember(self):
        """Once per tick after _geom: what the eye saw the opponent do joins the short memory a player
        reads a trajectory from. Nothing here is newer than the delayed view itself."""
        self.ov_mem = np.roll(self.ov_mem, 1, 2)
        self.ov_mem[:, :, 0] = np.clip(self.opp - self.opp_prev, -1.0, 1.0)
        self.sw_mem = np.roll(self.sw_mem, 1, 2)
        opp_sw = self.sim.ev.get("swing", np.zeros((self.n, 2), bool))[:, ::-1]
        self.sw_mem[:, :, 0] = opp_sw
        self.opp_sw_age = np.where(opp_sw, 0, np.minimum(self.opp_sw_age + 1, 99))

    def obs(self):
        s, r = self.sim, self.rules
        yr = np.radians(s.yaw.astype(np.float64))
        sy, cy = np.sin(yr), np.cos(yr)

        def local(v):  # world xz -> (forward, right) in the own view frame
            return -sy * v[..., 0] + cy * v[..., 2], -cy * v[..., 0] - sy * v[..., 2]

        rf, rr = local(self.rel)
        vf, vr = local(s.mot)
        lf, lr = local(self.lead_rel)
        ov = self.opp - self.opp_prev
        of, orr = local(ov)
        past = [c for k in (1, 2, 4) for c in (*local(self.ov_mem[:, :, k]), self.ov_mem[:, :, k, 1])]
        ye, oy = np.radians(self.yaw_err), np.radians(wrap(self.opp_yaw - self.want_yaw))
        half = r.platform_half
        # Open ground has no place to be: it reads as the middle of the walled arena everywhere.
        px, pz = (np.zeros_like(s.pos[..., 0]),) * 2 if r.open else (s.pos[..., 0], s.pos[..., 2])
        cols = [
            rf * POS_SCALE, rr * POS_SCALE, self.rel[..., 1] * 0.5, self.dist * POS_SCALE,
            np.clip(self.dist - s.reach, -3, 3) / 3.0,
            np.sin(ye), np.cos(ye), np.clip(self.yaw_err / 30.0, -1, 1), np.clip(self.yaw_err / 5.0, -1, 1),
            np.clip(self.pitch_err / 30.0, -1, 1), np.clip(self.pitch_err / 5.0, -1, 1), s.pitch / 90.0,
            vf * VEL_SCALE, vr * VEL_SCALE, s.mot[..., 1] * VEL_SCALE,
            of * VEL_SCALE, orr * VEL_SCALE, ov[..., 1] * VEL_SCALE,
            np.sin(oy), np.cos(oy), self.opp_ground, self.opp_block,
            s.on_ground, s.sprint, s.using, s.click_delay / 10.0, s.jump_ticks / 10.0,
            s.fall / 3.0, s.pos[..., 1] * 0.5,
            s.health / r.max_health, self.hurt / HURT_TICKS, self.opp_hurt / HURT_TICKS,
            px / half, pz / half, sy, cy,
            (half - np.abs(px)) * POS_SCALE, (half - np.abs(pz)) * POS_SCALE,
            np.broadcast_to((s.t / r.max_ticks)[:, None], (self.n, 2)),
            np.full((self.n, 2), 1.0 if r.walls or r.open else 0.0),
            self.turn[..., 0] / YAW_BINS[-1], self.turn[..., 1] / PITCH_BINS[-1],
            self.click_wait / max(self.hm.click_gap[1], 1), self.sneaking,
            # Appended last so older checkpoints load with zero weights on them.
            s.fresh, np.minimum(self.run, RUN_SCALE) / RUN_SCALE, np.minimum(self.opp_run, RUN_SCALE) / RUN_SCALE,
            *[c * VEL_SCALE for c in past], self.keys[..., 0] - 1.0, self.keys[..., 1] - 1.0,
            lf * POS_SCALE, lr * POS_SCALE, np.clip(self.lead_dist - s.reach, -3, 3) / 3.0,
            np.clip(self.lead_yaw_err / 30.0, -1, 1), np.clip(self.lead_yaw_err / 5.0, -1, 1),
            np.clip(self.lead_pitch_err / 30.0, -1, 1),
            # swing telegraph: the opponent's arm is visible before their rhythm lands.
            # reading it is what jump-reset timing and hit-selecting actually are.
            self.sw_mem[:, :, 1], self.sw_mem[:, :, 2], self.sw_mem[:, :, 4],
            self.opp_sw_age / 20.0,
            np.clip(self.opp_sw_age - self.hm.click_gap[0], 0, 20) / 20.0,
        ]
        o = np.stack([np.asarray(c, np.float32) for c in cols], -1)
        assert o.shape[-1] == OBS_DIM
        return o

    def step(self, act):
        """act: int array (N, 2, 9). Returns reward (N,2), done (N,), info."""
        s, rw = self.sim, self.rw
        a = act
        hp0 = s.health.copy()
        pos0 = s.pos.copy()
        yaw0 = s.yaw.copy()
        new = s.step(*self.motor(a))
        ev = s.ev
        hit_gap = s.t[:, None] - self.last_hit
        took = np.maximum(hp0 - s.health, 0) / self.rules.max_health
        gave = took[:, ::-1]
        rew = rw.damage * (gave - took)
        if not self.rules.damage_enabled:
            h = ev["hit"].astype(np.float64)
            rew = rw.hit * (h - h[:, ::-1])
        if rw.tradepen:
            rew = rew - rw.tradepen * ev["hit"][:, ::-1]
        self.hurt = np.where(ev["hit"][:, ::-1], HURT_TICKS, np.maximum(self.hurt - 1, 0))
        self.kb_stun = np.where(ev["hit"][:, ::-1], self.hm.kb_stun_ticks, np.maximum(self.kb_stun - 1, 0))
        self.opp_hurt = np.where(ev["hit"], HURT_TICKS, np.maximum(self.opp_hurt - 1, 0))
        if rw.combo:
            c = rw.combo * np.minimum(self.run, COMBO_CAP) * ev["hit"]
            rew = rew + c - c[:, ::-1]
        if rw.punish:
            self.osw_hist = np.roll(self.osw_hist, 1, 2)
            self.osw_hist[:, :, 0] = ev["swing"]
            pwin = self.osw_hist[:, ::-1, 2:9].any(2)       # the side you fight swung 2-8 ticks before this one
            pw = rw.punish * pwin * ev["hit"]
            rew = rew + pw - pw[:, ::-1]
        self.note_hits(ev["hit"], ev["hit"][:, ::-1])
        self.last_hit = np.where(ev["hit"], s.t[:, None], self.last_hit)
        self._geom()
        self._remember()
        far = self.prev_dist > s.reach
        if rw.swing:
            rew = rew + rw.swing * ev["c_hit"]
        if rw.air:
            rew = rew + rw.air * (ev["swing"] & ~ev["c_hit"])
        if rw.hitmove:
            yr = np.radians(yaw0.astype(np.float64))
            disp = (s.pos - pos0) * 20.0
            fspeed = -np.sin(yr) * disp[..., 0] + np.cos(yr) * disp[..., 2]
            rew = rew + rw.hitmove * hitmove_shape(s.t[:, None] - self.last_hit, fspeed)
        if rw.chain:
            ch = rw.chain * chain_shape(hit_gap) * ev["hit"]
            rew = rew + ch - ch[:, ::-1]
        if rw.reachuse or rw.kb:
            # Hit distance measured from pre-step positions: the strike happens before the
            # knockback moves anyone. The victim's post-step horizontal speed is the kb taken.
            rel0 = pos0[:, 1] - pos0[:, 0]
            hdist0 = np.sqrt((rel0 ** 2).sum(-1))
            vic_v = s.mot[:, ::-1]
            kbh = np.sqrt((vic_v[..., [0, 2]] ** 2).sum(-1))
            if rw.reachuse:
                ru = rw.reachuse * np.clip(hdist0[:, None] / np.maximum(s.reach, 1e-6), 0, 1) * ev["hit"]
                rew = rew + ru - ru[:, ::-1]
            if rw.kb:
                kbr = rw.kb * kbh * ev["hit"]
                rew = rew + kbr - kbr[:, ::-1]
        if rw.strafe:
            # Lateral speed in blocks/s relative to facing, matching the measured human
            # strafe magnitude (~1.2 blocks/s) but never paying for more than that. It only
            # pays inside the combo window — opponent freshly hit or still flying — because
            # strafing is for keeping the opponent in the hit line, not decoration.
            yr = np.radians(yaw0.astype(np.float64))
            disp = (s.pos - pos0) * 20.0
            rspeed = np.abs(np.cos(yr) * disp[..., 0] + np.sin(yr) * disp[..., 2])
            window = (self.opp_hurt > 0) & (self.dist < s.reach + 1.5)
            rew = rew + rw.strafe * window * np.clip(rspeed / 1.2, 0.0, 1.0)
        rew = rew + rw.approach * np.where(far, np.clip(self.prev_dist - self.dist, -1, 1), 0.0)
        rew = rew + rw.aim * np.clip(1.0 - np.abs(self.yaw_err) / 30.0, 0, 1) - self.motor_cost
        # A player keeps the opponent on screen even out of reach, where pitch has no other effect.
        hm = self.hm
        rew = rew - hm.gaze_cost * np.clip((np.abs(self.pitch_err) - hm.gaze_slack) / hm.gaze_full, 0, 1)
        w = s.winner
        fin = new
        rew[fin & (w == 0), 0] += rw.win
        rew[fin & (w == 0), 1] -= rw.win
        rew[fin & (w == 1), 1] += rw.win
        rew[fin & (w == 1), 0] -= rw.win
        info = dict(done=fin.copy(), winner=w.copy(), length=s.t.copy(), hits=s.hits.copy(),
                    hit=ev["hit"].copy(), crit=ev["crit"].copy(), sprint_hit=ev["sprint_hit"].copy(),
                    swing=ev["swing"].copy(), c_hit=ev["c_hit"].copy(),
                    close=(self.dist < s.reach + 0.5).copy())
        self._reset(fin)
        if fin.any():
            self._geom()
        self.prev_dist = self.dist.copy()
        return rew.astype(np.float32), fin, info


# --------------------------------------------------------------------------- bots
# Scripted opponents: curriculum targets and fixed yardsticks for evaluation only.
# They never produce training labels and are not part of the learned policy.
BOTS = ("idle", "chaser", "strafer", "rusher", "circler", "comboer", "punisher", "spacer", "jitter", "finisher")


def _bin(target, bins):
    return np.abs(bins[None, :] - target[:, None]).argmin(1)


def _comboer_state(env: DuelEnv, side: int, rng: np.random.Generator):
    """Persistent movement/click state for the comboer bot.

    The other scripted bots are memoryless. Human close combat is not: W-taps are two- or
    three-tick interruptions in forward pressure, and a strafe direction is held long enough
    to force the opponent to keep turning. State resets whenever the simulator starts a new fight.
    """
    allst = getattr(env, "_comboer_state", None)
    if allst is None or side not in allst or allst[side]["wt_len"].shape[0] != env.n:
        if allst is None:
            allst = {}
            env._comboer_state = allst
        allst[side] = dict(wt_len=np.zeros(env.n, np.int64), wt_cool=np.zeros(env.n, np.int64),
                           strafe_dir=np.ones(env.n, np.int64), strafe_ticks=np.zeros(env.n, np.int64),
                           click_wait=np.zeros(env.n, np.int64), prev_t=np.full(env.n, 10**9, np.int64))
    st = allst[side]
    new = env.sim.t < st["prev_t"]
    if new.any():
        st["wt_len"][new] = 0
        st["wt_cool"][new] = rng.integers(4, 14, new.sum())
        st["strafe_dir"][new] = 1
        st["strafe_ticks"][new] = 0
        st["click_wait"][new] = rng.integers(0, 5, new.sum())
    st["prev_t"] = env.sim.t.copy()
    return st


_REPLAY_CACHE = None


def _replay_data():
    """Recorded human key sequences: movement keys and click timing from real fights.

    Aim is NOT replayed — a recorded turn rate is meaningless against a new opponent,
    so the replay opponent aims live like the other scripted bots. What transfers is
    how a real player's feet move: strafe bursts, w-tap interruptions, jump timing.
    """
    global _REPLAY_CACHE
    if _REPLAY_CACHE is None:
        import os
        here = os.path.dirname(os.path.abspath(__file__))
        for path in (os.environ.get("MCPVP_REPLAY_NPZ", ""),
                     os.path.join(here, "..", "..", "data", "human2.npz"),
                     os.path.join(here, "..", "..", "data", "human.npz")):
            if path and os.path.exists(path):
                d = np.load(path)
                act, valid = d["act"], d["valid"] & (d["act"][:, 0] >= 0)
                _REPLAY_CACHE = dict(act=act, valid=valid, n=len(valid))
                break
        else:
            _REPLAY_CACHE = dict(act=np.zeros((1, 9), np.int64), valid=np.zeros(1, bool), n=1)
    return _REPLAY_CACHE


def _replay_state(env: DuelEnv, side: int, rng: np.random.Generator):
    """Per-env playback state: sequence position, mirror flag, last valid keys."""
    allst = getattr(env, "_replay_state", None)
    if allst is None or side not in allst or allst[side]["pos"].shape[0] != env.n:
        if allst is None:
            allst = {}
            env._replay_state = allst
        rd = _replay_data()
        allst[side] = dict(pos=rng.integers(0, rd["n"], env.n),
                           mirror=rng.random(env.n) < 0.5,
                           last=np.zeros((env.n, 9), np.int64),
                           prev_t=np.full(env.n, 10**9, np.int64))
    st = allst[side]
    new = env.sim.t < st["prev_t"]
    if new.any():
        rd = _replay_data()
        st["pos"][new] = rng.integers(0, rd["n"], int(new.sum()))
        st["mirror"][new] = rng.random(int(new.sum())) < 0.5
        st["last"][new] = 0
    st["prev_t"] = env.sim.t.copy()
    return st


def _exploiter_state(env: DuelEnv, side: int, rng: np.random.Generator):
    """Persistent state for the exploiter league bots: whiff memory, strafe/jitter rhythm."""
    allst = getattr(env, "_exploiter_state", None)
    if allst is None or side not in allst or allst[side]["whiff_age"].shape[0] != env.n:
        if allst is None:
            allst = {}
            env._exploiter_state = allst
        allst[side] = dict(whiff_age=np.full(env.n, 10**9, np.int64),
                           strafe_dir=np.ones(env.n, np.int64), strafe_ticks=np.zeros(env.n, np.int64),
                           fwd_ticks=np.zeros(env.n, np.int64), fwd=np.full(env.n, 2, np.int64),
                           my_hit_t=np.full(env.n, -10**9, np.int64),
                           got_hit_t=np.full(env.n, -10**9, np.int64),
                           p_close=np.full(env.n, 0.3), p_far=np.full(env.n, 2.0),
                           p_aggr=np.full(env.n, 0.6), p_jump=np.zeros(env.n), p_span=np.zeros((env.n, 2), np.int64),
                           prev_t=np.full(env.n, 10**9, np.int64))
    st = allst[side]
    new = env.sim.t < st["prev_t"]
    if new.any():
        k = int(new.sum())
        st["whiff_age"][new] = 10**9
        st["strafe_ticks"][new] = 0
        st["fwd_ticks"][new] = 0
        st["fwd"][new] = 2
        st["my_hit_t"][new] = -10**9
        st["got_hit_t"][new] = -10**9
        # exploiter parameters randomize every fight: a fixed exploiter gets solved once,
        # a distribution of them is a moving target that can't be memorized
        st["p_close"][new] = rng.uniform(0.15, 0.6, k)
        st["p_far"][new] = rng.uniform(1.2, 2.6, k)
        st["p_aggr"][new] = rng.uniform(0.45, 0.9, k)
        st["p_jump"][new] = rng.uniform(0.0, 0.45, k)
        st["p_span"][new] = np.stack([rng.integers(2, 5, k), rng.integers(6, 13, k)], 1)
    st["prev_t"] = env.sim.t.copy()
    return st


def bot_actions(kind: str, env: DuelEnv, side: int, rng: np.random.Generator):
    n = env.n
    a = np.zeros((n, 9), np.int64)
    a[:, 0] = a[:, 1] = 1
    a[:, 7], a[:, 8] = len(YAW_BINS) // 2, len(PITCH_BINS) // 2
    if kind == "idle":
        return a
    ye = env.yaw_err[:, side] + rng.normal(0, 2.0, n)
    pe = env.pitch_err[:, side] + rng.normal(0, 1.0, n)
    a[:, 7], a[:, 8] = _bin(ye.astype(np.float32), YAW_BINS), _bin(pe.astype(np.float32), PITCH_BINS)
    a[:, 0] = 2
    a[:, 3] = 1
    close = env.dist[:, side] < env.sim.reach[:, side] + 0.5
    # rusher: sprints in and never swings, like a player testing whether he gets comboed.
    a[:, 5] = close & (rng.random(n) < 0.5) & (kind != "rusher")   # ~10 CPS with jitter
    if kind in ("rusher", "circler"):
        # Holds one strafe key for 1.5 s at a time, so it comes in from the side and around.
        a[:, 1] = np.where(env.dist[:, side] < 6.0, ((env.sim.t // 30) + np.arange(n)) % 3, 1)
    if kind == "comboer":
        # Human-like close pressure measured from the owner's recordings: mostly forward, short
        # W-tap interruptions after landed hits, a strafe direction held for several ticks,
        # and one-tick click attempts separated by small irregular gaps; the shared hand model
        # turns those attempts into human-rate swings. Any unfair reach/raw-hand edge
        # comes from the shared training-only EdgeCfg, not from this bot itself.
        st = _comboer_state(env, side, rng)
        close = env.dist[:, side] < env.sim.reach[:, side] + 0.2
        active = st["wt_len"] > 0
        a[:, 0] = np.where(active, 1, 2)
        st["wt_len"] = np.maximum(st["wt_len"] - 1, 0)
        landed = env.sim.ev.get("hit", np.zeros((n, 2), bool))[:, side]
        start = close & ~active & (st["wt_cool"] == 0) & (landed | (rng.random(n) < 0.005))
        st["wt_len"][start] = rng.integers(2, 5, int(start.sum()))
        st["wt_cool"][start] = st["wt_len"][start] + rng.integers(8, 18, int(start.sum()))
        st["wt_cool"] = np.where(~active & ~start, np.maximum(st["wt_cool"] - 1, 0), st["wt_cool"])

        pick = st["strafe_ticks"] == 0
        if pick.any():
            near = env.dist[:, side] < 6.0
            u = rng.random(int(pick.sum()))
            # Close: bias toward circling right, as in the recordings. Far: mostly straight pressure.
            near_dir = np.where(u < 0.65, 2, np.where(u < 0.95, 0, 1))
            far_dir = np.where(u < 0.35, 2, np.where(u < 0.55, 0, 1))
            st["strafe_dir"][pick] = np.where(near[pick], near_dir, far_dir)
            st["strafe_ticks"][pick] = np.where(near[pick], rng.integers(4, 19, int(pick.sum())),
                                                rng.integers(10, 31, int(pick.sum())))
        a[:, 1] = st["strafe_dir"]
        st["strafe_ticks"] = np.maximum(st["strafe_ticks"] - 1, 0)

        a[:, 5] = 0
        can_click = close & (st["click_wait"] == 0) & (env.click_wait[:, side] == 0)
        a[can_click, 5] = 1
        st["click_wait"][can_click] = rng.integers(0, 3, int(can_click.sum()))
        st["click_wait"] = np.where(can_click, st["click_wait"], np.maximum(st["click_wait"] - 1, 0))
        a[:, 2] = close & (rng.random(n) < 0.18)
    if kind == "replay":
        rd = _replay_data()
        st = _replay_state(env, side, rng)
        pos = st["pos"] % rd["n"]
        raw = rd["act"][pos].copy()          # (n, 9) recorded keys for this tick
        valid = rd["valid"][pos]
        # invalid ticks (lag, unmodeled physics in conversion): hold the last valid keys
        raw[~valid] = st["last"][~valid]
        st["last"] = raw.copy()
        a[:, 0] = raw[:, 0]
        a[:, 1] = raw[:, 1]
        a[:, 2] = raw[:, 2]
        a[:, 3] = raw[:, 3]
        a[:, 4] = raw[:, 4]
        # mirror: flip strafe and yaw sign so sequences can't be memorized one way
        mir = st["mirror"]
        a[mir, 1] = np.where(raw[mir, 1] == 0, 2, np.where(raw[mir, 1] == 2, 0, 1))
        # click timing replayed, but only swing when the opponent is actually near:
        # air swings at nothing are noise, and the hand model turns attempts into swings
        a[:, 5] = (raw[:, 5] == 1) & (env.dist[:, side] < 4.5)
        st["pos"] = pos + 1
    if kind == "finisher":
        # The strictest teacher there is: a frame-perfect combo machine. It never swings into
        # hurt immunity — it positions during the victim's immune ticks and attacks the exact
        # frame immunity ends, sprint-chasing the knockback trajectory so the next hit is in
        # range when it does. Being on the receiving end is what unbreakable combos feel like;
        # escaping or preventing the first hit becomes the only survival strategy.
        st = _exploiter_state(env, side, rng)
        hit_ev = env.sim.ev.get("hit", np.zeros((n, 2), bool))
        st["my_hit_t"] = np.where(hit_ev[:, side], env.sim.t, st["my_hit_t"])
        immune = (env.sim.t - st["my_hit_t"]) < 10
        d = env.dist[:, side]
        reach = env.sim.reach[:, side]
        # range discipline: sprint-chase beyond reach, hold inside it — overshooting to
        # point-blank makes the angular tracking impossible, which is why humans w-tap.
        a[:, 0] = np.where(d > reach - 0.6, 2, 1)
        a[:, 3] = (d > reach + 0.4).astype(np.int64)
        pick = st["strafe_ticks"] == 0
        if pick.any():
            st["strafe_dir"][pick] = np.where(rng.random(int(pick.sum())) < 0.5, 0, 2)
            st["strafe_ticks"][pick] = rng.integers(4, 11, int(pick.sum()))
        st["strafe_ticks"] = np.maximum(st["strafe_ticks"] - 1, 0)
        a[:, 1] = np.where(env.dist[:, side] < 7.0, st["strafe_dir"], 1)
        # swing only when the victim can actually be hurt: the immunity-frame disciplinarian
        a[:, 5] = close & ~immune & (rng.random(n) < 0.85)
    if kind in ("punisher", "spacer", "jitter"):
        # Exploiter league: opponents built to punish the policy's habits, not to play fair.
        # They read ground-truth swing/stun state — they are training sparring partners,
        # and their job is to be maximally annoying in one specific way each.
        st = _exploiter_state(env, side, rng)
        opp = 1 - side
        d = env.dist[:, side]
        my_reach = env.sim.reach[:, side]
        op_reach = env.sim.reach[:, opp]
        swing_ev = env.sim.ev.get("swing", np.zeros((n, 2), bool))
        hit_ev = env.sim.ev.get("hit", np.zeros((n, 2), bool))
        whiffed = swing_ev[:, opp] & ~hit_ev[:, opp] & (d < op_reach + 2.5)
        st["whiff_age"] = np.where(whiffed, 0, st["whiff_age"] + 1)

        # shared strafe rhythm: direction held a few ticks, re-picked on expiry
        pick = st["strafe_ticks"] == 0
        if pick.any():
            st["strafe_dir"][pick] = np.where(rng.random(int(pick.sum())) < 0.5, 0, 2)
            lo, hi = st["p_span"][pick, 0], st["p_span"][pick, 1]
            st["strafe_ticks"][pick] = (lo + rng.random(int(pick.sum())) * (hi - lo)).astype(np.int64)
        st["strafe_ticks"] = np.maximum(st["strafe_ticks"] - 1, 0)
        a[:, 1] = np.where(d < 7.0, st["strafe_dir"], 1)
        # jump-resetting: the operator's counter to kb-lock combos, learned from his recordings.
        # airborne victims take altered knockback arcs — opponents that jump break combo metronomes,
        # forcing hit timing to adapt to jump rhythm instead of fixed immunity windows
        st["got_hit_t"] = np.where(hit_ev[:, opp], env.sim.t, st["got_hit_t"])
        just_hit = (env.sim.t - st["got_hit_t"]) <= 3
        # reactive jump-reset: jumping specifically as hits land is the real mechanic —
        # random hopping is the diluted version, this is how he actually broke the combos
        react = just_hit & (rng.random(n) < np.minimum(1.0, st["p_jump"] * 2.5))
        a[:, 2] = (d < 5.0) & ((rng.random(n) < st["p_jump"]) | react)

        if kind == "punisher":
            # Bait at the edge of the opponent's reach, dash in for a few ticks after a whiff.
            punish = st["whiff_age"] <= 6
            too_close = d < op_reach + st["p_close"]
            far = d > op_reach + st["p_far"]
            a[:, 0] = np.where(punish, 2, np.where(too_close, 0, np.where(far, 2, 1)))
            a[:, 3] = punish | far
            a[:, 5] = close & (punish | (rng.random(n) < 0.15)) & (rng.random(n) < st["p_aggr"])
        if kind == "spacer":
            # Never trades: only commits while the opponent is kb-stunned or hurt-flashing,
            # otherwise holds the gap just outside its reach.
            adv = (env.kb_stun[:, opp] > 0) | (env.hurt[:, opp] > 4) | (st["whiff_age"] <= 8)
            too_close = d < op_reach + st["p_close"]
            far = d > op_reach + st["p_far"] * 0.7
            a[:, 0] = np.where(adv & (d < my_reach + 1.5), 2,
                               np.where(too_close & ~adv, 0, np.where(far, 2, 1)))
            a[:, 3] = adv | far
            a[:, 5] = close & adv & (rng.random(n) < st["p_aggr"])
        if kind == "jitter":
            # Unpredictable target: strafe flips every few ticks, forward pressure stutters,
            # hops irregularly. Attacks whenever in range — it is a tracking exercise, not a coward.
            fpick = st["fwd_ticks"] == 0
            if fpick.any():
                u = rng.random(int(fpick.sum()))
                st["fwd"][fpick] = np.where(u < 0.7, 2, np.where(u < 0.85, 1, 0))
                st["fwd_ticks"][fpick] = rng.integers(4, 12, int(fpick.sum()))
            st["fwd_ticks"] = np.maximum(st["fwd_ticks"] - 1, 0)
            a[:, 0] = st["fwd"]
            a[:, 3] = st["fwd"] == 2
            a[:, 2] = (rng.random(n) < 0.04) & (d < 6.0)
    if kind == "strafer":
        phase = ((env.sim.t // 12) + np.arange(n)) % 3
        a[:, 1] = np.where(close, phase, 1)
        a[:, 2] = rng.random(n) < 0.05
    return a

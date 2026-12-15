#!/usr/bin/env python3
"""Summarize a JSONL Minecraft 1.8.9 packet recording.

Works with both the local relay recorder and the client Java-agent recorder. It scans only
packet-visible state: own movement/look/clicks, entity positions, velocity and hurt status.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


class Reader:
    def __init__(self, b):
        self.b, self.i = b, 0

    def take(self, fmt):
        if fmt[0] not in "@=<>!":
            fmt = ">" + fmt
        n = struct.calcsize(fmt)
        out = struct.unpack_from(fmt, self.b, self.i)
        self.i += n
        return out if len(out) != 1 else out[0]

    def varint(self):
        out = shift = 0
        while self.i < len(self.b):
            x = self.b[self.i]
            self.i += 1
            out |= (x & 0x7F) << shift
            if not x & 0x80:
                return out
            shift += 7
            if shift > 35:
                break
        raise ValueError("bad varint")

    def string(self):
        n = self.varint()
        out = self.b[self.i:self.i + n].decode("utf-8", "replace")
        self.i += n
        return out


def sb(x):
    return x - 256 if x > 127 else x


def yaw_byte(x):
    return sb(x) * 360.0 / 256.0


def active_bucket_counts(times):
    buckets = Counter(int(t) for t in times)
    return np.array(sorted(buckets.values()), float) if buckets else np.array([])


def burst_lengths(times, max_gap_ticks=4):
    if len(times) < 2:
        return np.array([len(times)] if times else [], dtype=float)
    iv = np.rint(np.diff(np.asarray(times)) * 20).astype(int)
    lens, cur = [], 1
    for gap in iv:
        if gap <= max_gap_ticks:
            cur += 1
        else:
            lens.append(cur)
            cur = 1
    lens.append(cur)
    return np.array(lens, dtype=float)


def post_hit_motion_curve(samples, hit_times, first=-5, last=12):
    """Forward/right speed in m/s around opponent-hurt events, by tick offset."""
    if len(samples) < 2 or not hit_times:
        return []
    a = np.asarray(samples, float)
    order = np.argsort(a[:, 0])
    a = a[order]
    yaw = np.unwrap(np.radians(a[:, 4]))
    out = []
    for off in range(first, last + 1):
        fwd_vals, right_vals = [], []
        for h in hit_times:
            t0, t1 = h + off / 20.0, h + (off + 1) / 20.0
            if t0 < a[0, 0] or t1 > a[-1, 0]:
                continue
            x0 = np.array([np.interp(t0, a[:, 0], a[:, k]) for k in (1, 3)])
            x1 = np.array([np.interp(t1, a[:, 0], a[:, k]) for k in (1, 3)])
            y0 = np.interp(t0, a[:, 0], yaw)
            d = (x1 - x0) * 20.0
            sy, cy = math.sin(y0), math.cos(y0)
            fwd_vals.append(float(-sy * d[0] + cy * d[1]))
            right_vals.append(float(-cy * d[0] - sy * d[1]))
        if fwd_vals:
            out.append({"offset_ticks": off,
                        "mean": float(np.mean(fwd_vals)),
                        "median": float(np.median(fwd_vals)),
                        "right_mean": float(np.mean(right_vals)),
                        "right_median": float(np.median(right_vals)),
                        "abs_right_mean": float(np.mean(np.abs(right_vals))),
                        "count": len(fwd_vals)})
    return out


def post_hit_forward_curve(samples, hit_times, first=-5, last=12):
    return post_hit_motion_curve(samples, hit_times, first, last)


def post_hit_distance_curve(own_samples, opp_samples, hit_times, first=-5, last=12):
    """Recorder-to-opponent distance around opponent-hurt events, by tick offset."""
    if len(own_samples) < 2 or len(opp_samples) < 2 or not hit_times:
        return []
    own = np.asarray(own_samples, float)
    opp = np.asarray(opp_samples, float)
    own = own[np.argsort(own[:, 0])]
    opp = opp[np.argsort(opp[:, 0])]
    lo = max(own[0, 0], opp[0, 0])
    hi = min(own[-1, 0], opp[-1, 0])
    out = []
    for off in range(first, last + 1):
        vals = []
        for h in hit_times:
            at = h + off / 20.0
            if at < lo or at > hi:
                continue
            a = np.array([np.interp(at, own[:, 0], own[:, k]) for k in (1, 2, 3)])
            b = np.array([np.interp(at, opp[:, 0], opp[:, k]) for k in (1, 2, 3)])
            vals.append(float(np.linalg.norm(a - b)))
        if vals:
            out.append({"offset_ticks": off,
                        "mean": float(np.mean(vals)),
                        "median": float(np.median(vals)),
                        "count": len(vals)})
    return out


def interp_series(samples, at, cols):
    if len(samples) < 2:
        return None
    a = np.asarray(samples, float)
    order = np.argsort(a[:, 0])
    a = a[order]
    if at < a[0, 0] or at > a[-1, 0]:
        return None
    return np.array([np.interp(at, a[:, 0], a[:, k]) for k in cols])


def interp_yaw(samples, at):
    if len(samples) < 2:
        return None
    a = np.asarray(samples, float)
    order = np.argsort(a[:, 0])
    a = a[order]
    if at < a[0, 0] or at > a[-1, 0]:
        return None
    yaw = np.unwrap(np.radians(a[:, 4]))
    return float(np.degrees(np.interp(at, a[:, 0], yaw)))


def first_after(times, at, limit_ticks=20):
    end = at + limit_ticks / 20.0
    later = [x for x in times if at < x <= end]
    return min(later) if later else None


def combo_stats(hit_times, taken_times):
    """Landed-hit runs, where being hurt ends the current run."""
    events = [(x, 1) for x in hit_times] + [(x, 0) for x in taken_times]
    events.sort()
    runs, cur = [], 0
    for _, hit in events:
        if hit:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    hits = sum(runs)
    return {"runs": len(runs),
            "len_mean": float(np.mean(runs)) if runs else 0.0,
            "len_median": float(np.median(runs)) if runs else 0.0,
            "len_p90": float(np.percentile(runs, 90)) if runs else 0.0,
            "long_hit_share": float(sum(x for x in runs if x >= 3) / hits) if hits else 0.0,
            "hits": hits}


def retaliation_summary(own_samples, opp_samples, hurt_times, swings, attack_uses=None):
    """Packet-visible response after the recorder owner is hurt."""
    if not hurt_times:
        return {"events": 0}
    delays, attack_delays, new_attack_delays, yaw0, yaw5, yaw10 = [], [], [], [], [], []
    expired = attack_expired = 0
    reactive_events = 0
    for h in hurt_times:
        hit = first_after(swings, h, 20)
        if hit is None:
            expired += 1
        else:
            delays.append((hit - h) * 20.0)
        if attack_uses is not None:
            ah = first_after(attack_uses, h, 20)
            if ah is None:
                attack_expired += 1
            else:
                attack_delays.append((ah - h) * 20.0)
            quiet_before = not any(h - 0.1 <= x < h for x in attack_uses)
            if quiet_before:
                reactive_events += 1
                if ah is not None:
                    new_attack_delays.append((ah - h) * 20.0)
        op = interp_series(opp_samples, h, (1, 2, 3))
        ow = interp_series(own_samples, h, (1, 2, 3))
        if op is None or ow is None:
            continue
        rel = op - ow
        want = math.degrees(math.atan2(-rel[0], rel[2]))
        for off, out in ((0.0, yaw0), (0.25, yaw5), (0.5, yaw10)):
            y = interp_yaw(own_samples, h + off)
            if y is not None:
                out.append(abs(wrap(want - y)))
    def med(x):
        return float(np.median(x)) if x else 0.0
    def p90(x):
        return float(np.percentile(x, 90)) if x else 0.0
    n = len(hurt_times)
    return {"events": n,
            "swing_median_ticks": med(delays),
            "swing_p90_ticks": p90(delays),
            "swing_within10_share": float(np.mean(np.array(delays) <= 10.0)) if delays else 0.0,
            "swing_within20_share": float(np.mean(np.array(delays) <= 20.0)) if delays else 0.0,
            "expired_no_swing": expired,
            "attack_median_ticks": med(attack_delays),
            "attack_p90_ticks": p90(attack_delays),
            "attack_within10_share": float(np.mean(np.array(attack_delays) <= 10.0)) if attack_delays else 0.0,
            "attack_within20_share": float(np.mean(np.array(attack_delays) <= 20.0)) if attack_delays else 0.0,
            "expired_no_attack": attack_expired,
            "reactive_events": reactive_events,
            "reactive_attack_median_ticks": med(new_attack_delays),
            "reactive_attack_p90_ticks": p90(new_attack_delays),
            "reactive_attack_within10_share": float(np.mean(np.array(new_attack_delays) <= 10.0)) if new_attack_delays else 0.0,
            "yaw_error_hurt_median": med(yaw0), "yaw_error_hurt_p90": p90(yaw0),
            "yaw_error_plus5_median": med(yaw5), "yaw_error_plus5_p90": p90(yaw5),
            "yaw_error_plus10_median": med(yaw10), "yaw_error_plus10_p90": p90(yaw10)}


def scan(path):
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
    head = rows[0] if rows and rows[0].get("v") == 1 else {}

    own = {"pos": None, "yaw": 0.0, "pitch": 0.0, "eid": None}
    ents = {}
    attacked = Counter()
    swings, attack_uses, close_swings = [], [], []
    click_snapshots = []
    pos_samples = defaultdict(int)
    own_hurt, opp_hurt, opp_velocity, own_velocity = [], [], [], []
    marks = []
    player_names = {}
    own_samples = []
    entity_samples = defaultdict(list)
    close_time = 0.0
    last_t = None
    errors = 0

    def dist_now():
        opp = choose_opp()
        if own["pos"] is None or opp is None or opp not in ents:
            return None
        a, b = np.array(own["pos"]), ents[opp]["pos"]
        return float(np.linalg.norm(a - b))

    def choose_opp():
        for eid, _ in attacked.most_common():
            if eid in ents and ents[eid].get("kind") == "player":
                return eid
        players = [eid for eid, e in ents.items() if e.get("kind") == "player"]
        if len(players) == 1:
            return players[0]
        return None

    for row in rows[1:] if rows and rows[0].get("v") == 1 else rows:
        if "mark" in row:
            marks.append((row.get("t", 0.0), row["mark"]))
            continue
        try:
            t, side, pid, p = row["t"], row["d"], row["id"], bytes.fromhex(row["p"])
        except Exception:
            continue
        d = dist_now()
        if last_t is not None and d is not None and d < 3.5:
            close_time += max(0.0, t - last_t)
        last_t = t
        try:
            if side == "c":
                if pid in (0x04, 0x06):
                    r = Reader(p)
                    own["pos"] = list(r.take(">ddd"))
                    if pid == 0x06:
                        own["yaw"], own["pitch"] = r.take(">ff")
                    own_samples.append((t, own["pos"][0], own["pos"][1], own["pos"][2], own["yaw"]))
                elif pid == 0x05:
                    r = Reader(p)
                    own["yaw"], own["pitch"] = r.take(">ff")
                    if own["pos"] is not None:
                        own_samples.append((t, own["pos"][0], own["pos"][1], own["pos"][2], own["yaw"]))
                elif pid == 0x0A:
                    swings.append(t)
                    if d is not None and d < 3.5:
                        close_swings.append(t)
                    opp = choose_opp()
                    snap = {"t": t, "dist": d, "yaw_err": None, "pitch_err": None}
                    if opp is not None and own["pos"] is not None and opp in ents:
                        rel = ents[opp]["pos"] - np.array(own["pos"])
                        want_yaw = math.degrees(math.atan2(-rel[0], rel[2]))
                        snap["yaw_err"] = wrap(want_yaw - own["yaw"])
                        hd = max(math.hypot(rel[0], rel[2]), 1e-6)
                        want_pitch = -math.degrees(math.atan2(rel[1] + 1.0 - 1.62, hd))
                        snap["pitch_err"] = want_pitch - own["pitch"]
                    click_snapshots.append(snap)
                elif pid == 0x02:
                    r = Reader(p)
                    target, typ = r.varint(), r.varint()
                    if typ == 1:
                        attacked[target] += 1
                        attack_uses.append(t)
            else:
                r = Reader(p)
                if pid == 0x01 and len(p) >= 4:
                    own["eid"] = struct.unpack_from(">i", p)[0]
                elif pid == 0x08 and len(p) >= 36:
                    # Server correction of the client player; useful after teleports/respawns.
                    x, y, z, yaw, pitch = struct.unpack_from(">dddff", p)
                    if own["pos"] is None:
                        own["pos"] = [x, y, z]
                        own["yaw"], own["pitch"] = yaw, pitch
                elif pid == 0x0C:
                    eid = r.varint()
                    uuid = r.take("16s")  # protocol-47 spawn-player UUID is binary, not text
                    x, y, z = r.take(">iii")
                    ents[eid] = {"pos": np.array([x / 32.0, y / 32.0, z / 32.0]), "kind": "player", "uuid": uuid}
                    entity_samples[eid].append((t, *ents[eid]["pos"]))
                    pos_samples[eid] += 1
                elif pid in (0x0E, 0x0F):
                    eid = r.varint()
                    r.take("B")  # object/mob type
                    x, y, z = r.take(">iii")
                    ents[eid] = {"pos": np.array([x / 32.0, y / 32.0, z / 32.0]), "kind": "entity"}
                    entity_samples[eid].append((t, *ents[eid]["pos"]))
                    pos_samples[eid] += 1
                elif pid == 0x13:
                    count = r.varint()
                    for _ in range(count):
                        ents.pop(r.varint(), None)
                elif pid == 0x38:
                    action, count = r.varint(), r.varint()
                    for _ in range(count):
                        uuid = r.take("16s")
                        if action == 0:
                            player_names[uuid] = r.string()
                            # gamemode, ping, optional display name follow; they are not needed here.
                elif pid in (0x15, 0x17):
                    eid = r.varint()
                    if eid in ents:
                        delta = np.array([sb(r.take("b")), sb(r.take("b")), sb(r.take("b"))]) / 32.0
                        ents[eid]["pos"] = ents[eid]["pos"] + delta
                        entity_samples[eid].append((t, *ents[eid]["pos"]))
                        pos_samples[eid] += 1
                elif pid == 0x18:
                    eid = r.varint()
                    if eid in ents:
                        x, y, z = r.take(">iii")
                        ents[eid]["pos"] = np.array([x / 32.0, y / 32.0, z / 32.0])
                        entity_samples[eid].append((t, *ents[eid]["pos"]))
                        pos_samples[eid] += 1
                elif pid == 0x12:
                    eid = r.varint()
                    if eid == own["eid"]:
                        own_velocity.append(t)
                    elif eid == choose_opp():
                        opp_velocity.append(t)
                elif pid == 0x1A:
                    eid, status = r.take("ib")
                    if status == 2:
                        if eid == own["eid"]:
                            own_hurt.append(t)
                        elif eid == choose_opp():
                            opp_hurt.append(t)
        except Exception:
            errors += 1

    opp = choose_opp()
    close_iv_ticks = np.rint(np.diff(np.asarray(close_swings)) * 20) if len(close_swings) > 1 else np.array([])
    bursts = burst_lengths(close_swings)
    active = active_bucket_counts(swings)
    yaw_errs = np.array([abs(x["yaw_err"]) for x in click_snapshots if x["yaw_err"] is not None], float)
    swing_dists = np.array([x["dist"] for x in click_snapshots if x["dist"] is not None], float)
    times = [r.get("t", 0.0) for r in rows[1:] if isinstance(r, dict) and "t" in r]
    duration = max(times) - min(times) if len(times) > 1 else 0.0
    clean_opp_hurt = [h for h in opp_hurt if not any(abs(h - x) <= 0.25 for x in own_hurt)]
    out = {
        "file": str(path),
        "name": head.get("name"),
        "server": head.get("server"),
        "source": head.get("source", "relay"),
        "duration_s": duration,
        "packets": sum(1 for r in rows if "id" in r),
        "parse_errors": errors,
        "opponent_entity": opp,
        "opponent_name": player_names.get(ents.get(opp, {}).get("uuid")) if opp is not None else None,
        "entity_count_seen": len(pos_samples),
        "swings": len(swings),
        "attack_use_packets": len(attack_uses),
        "close_time_s": close_time,
        "close_swings": len(close_swings),
        "close_clicks_per_s": len(close_swings) / max(close_time, 1e-9),
        "active_second_clicks_median": float(np.median(active)) if len(active) else 0.0,
        "active_second_clicks_p90": float(np.percentile(active, 90)) if len(active) else 0.0,
        "close_interval_median_ticks": float(np.median(close_iv_ticks)) if len(close_iv_ticks) else 0.0,
        "close_interval_p10_ticks": float(np.percentile(close_iv_ticks, 10)) if len(close_iv_ticks) else 0.0,
        "burst_len_median": float(np.median(bursts)) if len(bursts) else 0.0,
        "burst_len_mean": float(np.mean(bursts)) if len(bursts) else 0.0,
        "burst_len_p90": float(np.percentile(bursts, 90)) if len(bursts) else 0.0,
        "single_click_burst_share": float(np.mean(bursts == 1)) if len(bursts) else 0.0,
        "swing_dist_median": float(np.median(swing_dists)) if len(swing_dists) else 0.0,
        "swing_dist_p90": float(np.percentile(swing_dists, 90)) if len(swing_dists) else 0.0,
        "click_abs_yaw_error_median": float(np.median(yaw_errs)) if len(yaw_errs) else 0.0,
        "click_abs_yaw_error_p90": float(np.percentile(yaw_errs, 90)) if len(yaw_errs) else 0.0,
        "opponent_hurt_events": len(opp_hurt),
        "own_hurt_events": len(own_hurt),
        "opponent_velocity_events": len(opp_velocity),
        "own_velocity_events": len(own_velocity),
        "marks": len(marks),
        "post_hit_forward_speed": post_hit_motion_curve(own_samples, opp_hurt),
        "post_clean_hit_forward_speed": post_hit_motion_curve(own_samples, clean_opp_hurt),
        "post_hit_distance": post_hit_distance_curve(own_samples, entity_samples.get(opp, []), opp_hurt),
        "post_clean_hit_distance": post_hit_distance_curve(own_samples, entity_samples.get(opp, []), clean_opp_hurt),
        "clean_hit_events": len(clean_opp_hurt),
        "post_taken_forward_speed": post_hit_motion_curve(own_samples, own_hurt),
        "retaliation": retaliation_summary(own_samples, entity_samples.get(choose_opp(), []), own_hurt, swings, attack_uses),
        "combo_given": combo_stats(opp_hurt, own_hurt),
        "combo_taken": combo_stats(own_hurt, opp_hurt),
        "hurt_given_interval_median_ticks": float(np.median(np.diff(opp_hurt) * 20.0)) if len(opp_hurt) > 1 else 0.0,
        "hurt_given_interval_p90_ticks": float(np.percentile(np.diff(opp_hurt) * 20.0, 90)) if len(opp_hurt) > 1 else 0.0,
        "hurt_taken_interval_median_ticks": float(np.median(np.diff(own_hurt) * 20.0)) if len(own_hurt) > 1 else 0.0,
        "hurt_taken_interval_p90_ticks": float(np.percentile(np.diff(own_hurt) * 20.0, 90)) if len(own_hurt) > 1 else 0.0,
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recording", type=Path)
    ap.add_argument("--out", type=Path, help="write the summary JSON here")
    args = ap.parse_args()
    out = scan(args.recording)
    text = json.dumps(out, indent=2, sort_keys=True)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()

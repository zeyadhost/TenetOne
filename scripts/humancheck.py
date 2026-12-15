"""Score how human a checkpoint's hands and eyes look, from simulator self-play.

    python scripts/humancheck.py --ckpt runs/medium_v3/best.pt

Each metric is compared with a range a person can produce. The ranges are estimates until
real recordings replace them (see LIMITS); a metric outside its range fails the check.
Exit code is 1 when any metric fails, so this can gate a checkpoint.
"""
import argparse
import json
import sys

import numpy as np
import torch
import yaml

from mcpvp.rl.env import ACTION_DIMS
from mcpvp.rl.train import make_env
from match import STAGES, load

TPS = 20.0
SEED = 4242
# metric: (low, high). Estimated from what a mouse-and-keyboard player can do at 20 ticks/s.
LIMITS = {
    "clicks_per_s": (1.0, 20.0),
    # Owner directive: aggressive spam clicking is wanted; jitter/butterfly clicking is
    # physically 16-20 clicks/s, so the cap sits at the tick ceiling, not the median human.
    "close_clicks_per_s": (3.0, 20.0),       # measured owner boxing: about 8.6/s when close in the long recording
    "click_interval_cv": (0.15, None),          # a metronome has 0
    "same_interval_run_share": (None, 0.9),     # share of clicks in runs of 5+ identical gaps; spam bursts make long 1-tick runs
    "turn_deg_per_tick_p99": (None, 45.0),
    "turn_deg_per_tick_max": (None, 120.0),
    "turn_accel_deg_p99": (None, 40.0),
    "turn_reversals_per_s": (None, 4.0),
    "pitch_off_target_share": (None, 0.25),     # looking 20+ degrees above/below the opponent
    "sneak_toggles_per_s": (None, 1.0),
    "block_toggles_per_s": (None, 3.0),
    "key_changes_per_s": (None, 12.0),
    "out_of_reach_click_share": (0.005, 0.9),   # people swing at air sometimes, not always
}


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def measure(net, cfg, stage="combo", envs=512, ticks=1200, dev="cuda"):
    stage = next(s for s in cfg["stages"] if s["name"] == stage)
    env = make_env(cfg, stage, envs, SEED)
    s = env.sim
    yaw0, d0 = s.yaw.copy(), np.zeros_like(s.yaw)
    last_click = np.full((envs, 2), -1)
    gaps, speed, accel = [], [], []
    n = dict(ticks=0, clicks=0, close_ticks=0, close_clicks=0, far_clicks=0, rev=0, off=0, sneak=0, block=0, keys=0)
    sec_click = np.zeros((envs, 2), np.int32)
    active_seconds = []
    keys0, sn0, bl0 = env.keys.copy(), env.sneaking.copy(), env.blocking.copy()
    for t in range(ticks):
        obs = env.obs()
        with torch.no_grad():
            act = net.act(torch.from_numpy(obs.reshape(envs * 2, -1)).to(dev))[0].cpu().numpy()
        dist, perr = env.dist.copy(), env.pitch_err.copy()
        _, done, info = env.step(act.reshape(envs, 2, len(ACTION_DIMS)))
        live = ~done[:, None] & np.ones((1, 2), bool)
        d = wrap(s.yaw - yaw0)
        speed.append(np.abs(d[live]))
        accel.append(np.abs((d - d0)[live]))
        n["rev"] += int(((np.sign(d) * np.sign(d0) < 0) & (np.abs(d) > 1) & (np.abs(d0) > 1) & live).sum())
        click = info["swing"] & live
        close = dist <= s.reach + 0.5
        g = (t - last_click)[click & (last_click >= 0)]
        gaps.append(g[g < 40])
        last_click = np.where(click, t, last_click)
        last_click[done] = -1
        n["clicks"] += int(click.sum())
        n["close_ticks"] += int((live & close).sum())
        n["close_clicks"] += int((click & close).sum())
        n["far_clicks"] += int((click & (dist > s.reach + 0.5)).sum())
        sec_click += click
        if (t + 1) % 20 == 0:
            active_seconds.extend(sec_click[sec_click > 0].tolist())
            sec_click[:] = 0
        n["off"] += int(((np.abs(perr) > 20) & live).sum())
        n["sneak"] += int(((env.sneaking != sn0) & live).sum())
        n["block"] += int(((env.blocking != bl0) & live).sum())
        n["keys"] += int(((env.keys != keys0).sum(-1) * live).sum())
        n["ticks"] += int(live.sum())
        keys0, sn0, bl0 = env.keys.copy(), env.sneaking.copy(), env.blocking.copy()
        yaw0, d0 = s.yaw.copy(), np.where(live, d, 0.0)
    gaps, speed, accel = np.concatenate(gaps), np.concatenate(speed), np.concatenate(accel)
    same = np.zeros(len(gaps), bool)       # approximate: runs counted over the pooled gap list
    run = 1
    for i in range(1, len(gaps)):
        run = run + 1 if gaps[i] == gaps[i - 1] else 1
        if run >= 5:
            same[i - 4:i + 1] = True
    sec = n["ticks"] / TPS
    active_seconds = np.array(active_seconds or [0], dtype=float)
    return {
        "clicks_per_s": n["clicks"] / sec,
        "close_clicks_per_s": n["close_clicks"] / max(n["close_ticks"] / TPS, 1e-9),
        "active_second_clicks_median": float(np.median(active_seconds)),
        "active_second_clicks_p90": float(np.percentile(active_seconds, 90)),
        "click_interval_median_ticks": float(np.median(gaps)),
        "click_interval_p90_ticks": float(np.percentile(gaps, 90)),
        "click_interval_cv": float(gaps.std() / max(gaps.mean(), 1e-9)),
        "same_interval_run_share": float(same.mean()),
        "turn_deg_per_tick_p99": float(np.percentile(speed, 99)),
        "turn_deg_per_tick_max": float(speed.max()),
        "turn_accel_deg_p99": float(np.percentile(accel, 99)),
        "turn_reversals_per_s": n["rev"] / sec,
        "pitch_off_target_share": n["off"] / n["ticks"],
        "sneak_toggles_per_s": n["sneak"] / sec,
        "block_toggles_per_s": n["block"] / sec,
        "key_changes_per_s": n["keys"] / sec,
        "out_of_reach_click_share": n["far_clicks"] / max(n["clicks"], 1),
    }


def judge(m):
    out = {}
    for k, (lo, hi) in LIMITS.items():
        ok = (lo is None or m[k] >= lo) and (hi is None or m[k] <= hi)
        out[k] = dict(value=round(m[k], 4), low=lo, high=hi, ok=bool(ok))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--stage", default="combo")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net, ck = load(a.ckpt, dev)
    cfg = yaml.safe_load(open(STAGES))
    if isinstance(ck.get("cfg"), dict) and "human" in ck["cfg"]:
        cfg["human"] = ck["cfg"]["human"]
    res = judge(measure(net, cfg, a.stage, dev=dev))
    failed = [k for k, v in res.items() if not v["ok"]]
    print(json.dumps(dict(metrics=res, failed=failed, human=not failed), indent=1))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

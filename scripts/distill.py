"""Teach one checkpoint to play like another: the student copies the teacher's choices and value
estimates on positions from games both of them play, then goes back to normal training.

Used to bring a larger model up to a smaller, further-trained one, so its extra capacity starts
from the best play found so far instead of from behind it.
"""
import argparse
import copy
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from match import load  # noqa: E402

from mcpvp.rl.env import ACTION_DIMS  # noqa: E402
from mcpvp.rl.train import make_env  # noqa: E402

SEED = 424242


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--student", required=True, help="checkpoint to start from; its size is kept")
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--envs", type=int, default=4096, help="games per rule set")
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--stage", default="combo")
    a = ap.parse_args()
    dev = "cuda"
    teacher, tck = load(a.teacher, dev)
    student, sck = load(a.student, dev)
    student.train()
    cfg = tck["cfg"]
    stage = next(s for s in cfg["stages"] if s["name"] == a.stage)
    parts = stage.get("mix") or [dict(rules=stage["rules"])]
    envs = [make_env(cfg, dict(stage, rules=p["rules"]), a.envs, SEED + i) for i, p in enumerate(parts)]
    opt = torch.optim.Adam(student.parameters(), lr=a.lr)
    scaler = torch.amp.GradScaler("cuda")     # FP16: the T4 has no BF16
    rng = np.random.default_rng(SEED)
    end, it, t0 = time.time() + a.minutes * 60, 0, time.time()
    while time.time() < end:
        obs = np.concatenate([e.obs() for e in envs])              # (N, 2, obs)
        x = torch.from_numpy(obs).to(dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            t_logits = teacher.actor(x).float()
            t_val = teacher.value(x)
        with torch.autocast("cuda", dtype=torch.float16):
            s_logits = student.actor(x).float()
            s_val = student.value(x)
        kl = 0.0
        for tl, sl in zip(t_logits.split(ACTION_DIMS, -1), s_logits.split(ACTION_DIMS, -1)):
            tp = torch.log_softmax(tl, -1)
            kl = kl + (tp.exp() * (tp - torch.log_softmax(sl, -1))).sum(-1).mean()
        v = torch.nn.functional.mse_loss(s_val, t_val)
        opt.zero_grad(set_to_none=True)
        scaler.scale(kl + 0.5 * v).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        # The student steers a growing share of the games, so it is corrected on the positions
        # its own mistakes lead to, not only on the teacher's.
        share = min(0.8, it / 4000)
        with torch.no_grad():
            ta = torch.stack([torch.distributions.Categorical(logits=l).sample() for l in t_logits.split(ACTION_DIMS, -1)], -1)
            sa = torch.stack([torch.distributions.Categorical(logits=l).sample() for l in s_logits.split(ACTION_DIMS, -1)], -1)
        pick = torch.from_numpy(rng.random(obs.shape[:2]) < share).to(dev)[..., None]
        act = torch.where(pick, sa, ta).cpu().numpy()
        for i, e in enumerate(envs):
            e.step(act[i * a.envs:(i + 1) * a.envs])
        it += 1
        if it % 200 == 0:
            print(f"it={it} min={(time.time() - t0) / 60:.1f} kl={float(kl):.4f} v={float(v):.4f} student_share={share:.2f}", flush=True)
    out = copy.copy(sck)
    out.update(model=student.state_dict(), cfg=dict(sck["cfg"], reward=cfg["reward"]), distilled_from=a.teacher)
    out.pop("opt", None)
    out.pop("scaler", None)
    torch.save(out, a.out)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()

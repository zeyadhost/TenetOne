"""PPO on the bridging exercise, from random weights, with a gap-length curriculum.

Separate from the duel trainer so it can run alongside it. Evaluation always uses plain
starts (centre of the start platform, random facing) on seeds never used for training.
"""
from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import os
import time
from multiprocessing import shared_memory

import numpy as np
import torch
import yaml

from mcpvp.rl.bridge import ACTION_DIMS, OBS_DIM, BridgeCfg, BridgeEnv
from mcpvp.rl.model import Policy, fit_obs

INFO = ("success", "fell", "length", "gap", "placed", "front")


def _layout(n):
    lay = dict(obs=((n, OBS_DIM), np.float32), act=((n, len(ACTION_DIMS)), np.int64),
               rew=((n,), np.float32), done=((n,), np.bool_))
    lay.update({k: ((n,), np.int64) for k in INFO})
    return lay


def _worker(conn, names, n, lo, hi, seed):
    shms = {k: shared_memory.SharedMemory(name=v) for k, v in names.items()}
    A = {k: np.ndarray(s, d, buffer=shms[k].buf) for k, (s, d) in _layout(n).items()}
    sl, env = slice(lo, hi), None
    try:
        while True:
            cmd, arg = conn.recv()
            if cmd == "config":
                env = BridgeEnv(hi - lo, BridgeCfg(**arg["cfg"]), seed=seed + arg["seed"])
                A["obs"][sl] = env.obs()
            elif cmd == "step":
                rew, done, info = env.step(A["act"][sl])
                A["rew"][sl], A["done"][sl] = rew, done
                for k in INFO:
                    A[k][sl] = info[k]
                A["obs"][sl] = env.obs()
            elif cmd == "close":
                break
            conn.send(0)
    finally:
        for s in shms.values():
            s.close()


class VecBridge:
    def __init__(self, n, workers, seed):
        self.n = n
        lay = _layout(n)
        self.shms = {k: shared_memory.SharedMemory(create=True, size=int(np.prod(s)) * np.dtype(d).itemsize)
                     for k, (s, d) in lay.items()}
        self.A = {k: np.ndarray(s, d, buffer=self.shms[k].buf) for k, (s, d) in lay.items()}
        ctx = mp.get_context("spawn")   # the parent holds a CUDA context
        b = np.linspace(0, n, workers + 1).astype(int)
        self.conns, self.procs = [], []
        for w in range(workers):
            x, y = ctx.Pipe()
            p = ctx.Process(target=_worker, daemon=True,
                            args=(y, {k: s.name for k, s in self.shms.items()}, n, int(b[w]), int(b[w + 1]),
                                  seed + 100003 * w))
            p.start()
            self.conns.append(x)
            self.procs.append(p)

    def _all(self, msg):
        for c in self.conns:
            c.send(msg)
        for c in self.conns:
            c.recv()

    def configure(self, cfg, seed):
        self._all(("config", dict(cfg=cfg, seed=seed)))

    def obs(self):
        return self.A["obs"].copy()

    def step(self, act):
        self.A["act"][:] = act
        self._all(("step", None))
        return self.A["rew"].copy(), self.A["done"].copy(), {k: self.A[k].copy() for k in INFO}

    def close(self):
        for c in self.conns:
            c.send(("close", None))
        for p in self.procs:
            p.join(timeout=5)
        for s in self.shms.values():
            s.close()
            s.unlink()


class BridgeTrainer:
    def __init__(self, cfg):
        self.cfg, p = cfg, cfg["ppo"]
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(cfg["seed"])
        self.policy = Policy(cfg["hidden"], OBS_DIM, ACTION_DIMS).to(self.dev)
        self.opt = torch.optim.Adam(self.policy.parameters(), lr=p["lr"], eps=1e-5)
        self.amp = bool(p["amp"]) and self.dev.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.it, self.steps, self.stage_i = 0, 0, 0
        self.dir = cfg["run_dir"]
        os.makedirs(self.dir, exist_ok=True)
        self.resume()
        self.env = VecBridge(cfg["n_envs"], cfg["workers"], cfg["seed"])
        self.env.configure(self.stage_cfg(), 1000 * self.stage_i + self.it)

    @property
    def stage(self):
        return self.cfg["stages"][self.stage_i]

    def stage_cfg(self, plain=False):
        c = dict(self.cfg["env"], **self.stage.get("env", {}))
        if plain:
            c.update(edge_start=0.0, partial_start=0.0)
        return c

    def save(self, tag=None):
        s = dict(model=self.policy.state_dict(), opt=self.opt.state_dict(), scaler=self.scaler.state_dict(),
                 it=self.it, steps=self.steps, stage=self.stage_i, cfg=self.cfg)
        path = os.path.join(self.dir, f"{tag or f'ckpt_{self.it:07d}'}.pt")
        torch.save(s, path + ".tmp")
        os.replace(path + ".tmp", path)
        if tag is None:
            for old in sorted(glob.glob(os.path.join(self.dir, "ckpt_*.pt")))[:-self.cfg["checkpoint"]["keep"]]:
                os.remove(old)

    def resume(self):
        ck = sorted(glob.glob(os.path.join(self.dir, "ckpt_*.pt")))
        if ck:
            s = torch.load(ck[-1], map_location=self.dev, weights_only=False)
            state, widened = fit_obs(s["model"], OBS_DIM)
            self.policy.load_state_dict(state)
            if not widened:      # the optimiser's moments are shaped like the old input layer
                self.opt.load_state_dict(s["opt"])
            self.scaler.load_state_dict(s["scaler"])
            self.it, self.steps, self.stage_i = s["it"], s["steps"], s["stage"]
            print(f"resumed {ck[-1]} it={self.it}", flush=True)

    @torch.no_grad()
    def infer(self, obs, greedy=False):
        o = torch.from_numpy(obs).to(self.dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            a, lp = self.policy.act(o, greedy)
            v = self.policy.value(o)
        return a.cpu().numpy(), lp.cpu().numpy(), v.cpu().numpy()

    def iteration(self):
        p, env, T = self.cfg["ppo"], self.env, self.cfg["rollout"]
        n = env.n
        B = dict(obs=np.zeros((T, n, OBS_DIM), np.float32), act=np.zeros((T, n, len(ACTION_DIMS)), np.int64),
                 logp=np.zeros((T, n), np.float32), val=np.zeros((T + 1, n), np.float32),
                 rew=np.zeros((T, n), np.float32), done=np.zeros((T, n), bool))
        st = dict(ep=0, succ=0, fell=0, placed=0, front=0)
        self.policy.eval()
        t0 = time.time()
        for t in range(T):
            obs = env.obs()
            a, lp, v = self.infer(obs)
            r, d, info = env.step(a)
            B["obs"][t], B["act"][t], B["logp"][t], B["val"][t], B["rew"][t], B["done"][t] = obs, a, lp, v, r, d
            st["ep"] += int(d.sum()); st["succ"] += int(info["success"][d].sum()); st["fell"] += int(info["fell"][d].sum())
            st["placed"] += int(info["placed"][d].sum()); st["front"] += int(info["front"][d].sum())
        B["val"][T] = self.infer(env.obs())[2]
        t_col = time.time() - t0
        adv, last = np.zeros((T, n), np.float32), np.zeros(n, np.float32)
        for t in reversed(range(T)):
            nd = (~B["done"][t]).astype(np.float32)
            delta = B["rew"][t] + p["gamma"] * B["val"][t + 1] * nd - B["val"][t]
            last = delta + p["gamma"] * p["lam"] * nd * last
            adv[t] = last
        ret = adv + B["val"][:T]
        to = lambda x: torch.from_numpy(np.ascontiguousarray(x.reshape(T * n, *x.shape[2:]))).to(self.dev)
        obs_t, act_t, logp_t, adv_t, ret_t = to(B["obs"]), to(B["act"]), to(B["logp"]), to(adv), to(ret)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        N = T * n
        self.policy.train()
        agg, nb = dict(ent=0.0, kl=0.0), 0
        for _ in range(p["epochs"]):
            perm = torch.randperm(N, device=self.dev)
            for i in range(0, N, p["minibatch"]):
                j = perm[i:i + p["minibatch"]]
                with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
                    logp, ent, val = self.policy.evaluate(obs_t[j], act_t[j])
                ratio = (logp - logp_t[j]).exp()
                pl = -torch.min(ratio * adv_t[j], ratio.clamp(1 - p["clip"], 1 + p["clip"]) * adv_t[j]).mean()
                loss = pl + p["vf_coef"] * 0.5 * (val - ret_t[j]).pow(2).mean() - p["ent_coef"] * ent.mean()
                self.opt.zero_grad(set_to_none=True)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.opt)
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), p["max_grad_norm"])
                self.scaler.step(self.opt)
                self.scaler.update()
                agg["ent"] += ent.mean().item(); agg["kl"] += (logp_t[j] - logp).mean().item(); nb += 1
        self.it += 1
        self.steps += N
        ep = max(st["ep"], 1)
        return dict(it=self.it, steps=self.steps, stage=self.stage["name"], sps=int(N / (time.time() - t0)),
                    collect_sps=int(N / t_col), success=st["succ"] / ep, fell=st["fell"] / ep,
                    placed=st["placed"] / ep, front=st["front"] / ep, episodes=st["ep"],
                    reward=float(B["rew"].mean()), **{k: v / nb for k, v in agg.items()})

    def evaluate(self):
        """Greedy policy, plain starts, held-out seeds; success/fall rate per gap length."""
        ev = self.cfg["eval"]
        self.policy.eval()
        out = {}
        for gap in ev["gaps"]:
            c = dict(self.stage_cfg(plain=True), gap=(gap, gap))
            env = BridgeEnv(ev["n_envs"], BridgeCfg(**c), seed=ev["seed"] + gap)
            res = np.full(env.n, -1)
            placed = np.zeros(env.n)
            took = np.zeros(env.n)
            for t in range(c["max_ticks"] + 1):
                _, d, info = env.step(self.infer(env.obs(), greedy=True)[0])
                first = d & (res == -1)
                res[first] = np.where(info["success"][first], 1, np.where(info["fell"][first], 2, 0))
                placed[first] = info["placed"][first]
                took[first] = t + 1
                if (res != -1).all():
                    break
            out[gap] = dict(success=float((res == 1).mean()), fell=float((res == 2).mean()),
                            placed=float(placed.mean()),
                            ticks=float(took[res == 1].mean()) if (res == 1).any() else 0.0)
        return out

    def run(self):
        cfg = self.cfg
        log = open(os.path.join(self.dir, "metrics.jsonl"), "a")
        while self.steps < float(cfg["total_steps"]):
            m = self.iteration()
            if self.it % cfg["eval"]["every"] == 0:
                res = self.evaluate()
                m["eval"] = res
                pr = self.stage.get("promote")
                if pr and res[pr["gap"]]["success"] >= pr["success"] and self.stage_i + 1 < len(cfg["stages"]):
                    self.stage_i += 1
                    m["promoted_to"] = self.stage["name"]
                    self.env.configure(self.stage_cfg(), 1000 * self.stage_i + self.it)
                self.save("best" if "promoted_to" in m else "latest")
            if self.it % cfg["checkpoint"]["every"] == 0:
                self.save()
            log.write(json.dumps(m) + "\n"); log.flush()
            if self.it % 5 == 0 or "eval" in m:
                print(" ".join(f"{k}={m[k]:.3g}" if isinstance(m[k], float) else f"{k}={m[k]}"
                               for k in ("it", "steps", "stage", "sps", "success", "fell", "placed", "front", "ent", "kl")),
                      flush=True)
                if "eval" in m:
                    print("  eval", {g: (round(v["success"], 3), round(v["fell"], 3), round(v["ticks"])) for g, v in m["eval"].items()},
                          m.get("promoted_to", ""), flush=True)
        self.save()
        self.env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/bridge.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    for kv in a.set:
        k, v = kv.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    BridgeTrainer(cfg).run()


if __name__ == "__main__":
    main()

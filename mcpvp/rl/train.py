"""PPO with league self-play, curriculum, evaluation, Elo, checkpoints and auto-resume."""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import time

import numpy as np
import torch
import yaml

from mcpvp.rl.env import (ACTION_DIMS, BOTS, EDGE_RAW, EDGE_REACH, OBS_DIM, DuelEnv, EdgeCfg, HumanCfg,
                          RewardCfg, bot_actions)
from mcpvp.rl.model import Policy, fit_obs
from mcpvp.rl.vec import VecDuelEnv
from mcpvp.sim.duel import Rules

ELO_START, ELO_K = 1000.0, 24.0


def make_env(cfg, stage, n, seed):
    return DuelEnv(n, Rules(**stage["rules"]), RewardCfg(**cfg["reward"]), seed=seed,
                   start_dist=stage.get("start_dist"), yaw_noise=stage.get("yaw_noise", 180.0),
                   max_latency=cfg["max_latency"], human=HumanCfg(**cfg.get("human", {})))


def split_envs(n, mix, pool_ready):
    """Assign contiguous env slices to opponent kinds. Pool share falls back to mirror until snapshots exist."""
    mix = dict(mix)
    if not pool_ready and "pool" in mix:
        mix["mirror"] = mix.get("mirror", 0) + mix.pop("pool")
    tot, out, start = sum(mix.values()), {}, 0
    kinds = list(mix)
    for i, k in enumerate(kinds):
        end = n if i == len(kinds) - 1 else start + int(round(n * mix[k] / tot))
        out[k] = np.arange(start, end)
        start = end
    return out


COMBO_HITS = 3   # a run this long counts as a combo in the logged share of hits
BC_DIMS = (0, 1, 2, 3, 5)   # movement keys + attack timing; aim/use/sneak stay RL-learned

class Trainer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(cfg["seed"])
        self.rng = np.random.default_rng(cfg["seed"])
        self.policy = Policy(cfg["hidden"]).to(self.dev)
        p = cfg["ppo"]
        self.opt = torch.optim.Adam(self.policy.parameters(), lr=p["lr"], eps=1e-5)
        self.amp = bool(p["amp"]) and self.dev.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.it, self.steps, self.stage_i = 0, 0, 0
        self.pool: list[dict] = []          # {name, state}
        self._bc = None
        self.elo = {b: ELO_START for b in BOTS}
        self.elo["learner"] = ELO_START
        self.best_elo = -1e9
        self.dir = cfg["run_dir"]
        os.makedirs(os.path.join(self.dir, "pool"), exist_ok=True)
        self.resume()
        # Champion entries (foreign generations) are injected as files, not listed in checkpoints.
        have = {p["name"] for p in self.pool}
        for f in sorted(glob.glob(os.path.join(self.dir, "pool", "champ_*.pt"))):
            name = os.path.basename(f)[:-3]
            if name not in have:
                self.pool.append(dict(name=name, state=fit_obs(torch.load(f, map_location=self.dev, weights_only=False))[0]))
        for p_ in self.pool:   # champions enter the elo table however they arrived — files or checkpoint lists
            self.elo.setdefault(p_["name"], ELO_START)
        if cfg.get("stage"):   # train one named stage, wherever the checkpoint had got to
            self.stage_i = [st["name"] for st in cfg["stages"]].index(cfg["stage"])
        self.aux_coef = float(cfg.get("aux_coef", 0.0))
        self._aux_tap = {}
        if self.aux_coef > 0:
            import torch.nn as nn
            tap_w = self.policy.hidden[min(1, len(self.policy.hidden) - 1)]
            self.aux_head = nn.Sequential(nn.Linear(tap_w, 256), nn.SiLU(), nn.Linear(256, 1)).to(self.dev)
            self.aux_opt = torch.optim.Adam(self.aux_head.parameters(), lr=3e-4)
            def _aux_hook(mod, inp, out):
                self._aux_tap["h"] = out
            # actor sequential: [lin, ln, silu] per hidden layer; index 5 = second layer's activation
            self.policy.actor[min(5, len(self.policy.actor) - 2)].register_forward_hook(_aux_hook)
        print(f"model size={cfg['hidden']} parameters={self.policy.n_params():,}", flush=True)
        self.env = VecDuelEnv(cfg["n_envs"], cfg["workers"], cfg["reward"], cfg["max_latency"], cfg["seed"], cfg.get("human"), cfg.get("edge"))
        self.env.configure(self.stage, 1000 * self.stage_i + self.it)
        self.opp_net = Policy(cfg["hidden"]).to(self.dev).eval()
        self._opp_nets = {}

    def bc_data(self):
        """Human demonstration (obs, act) tensors for behaviour cloning, valid ticks only."""
        if self._bc is None:
            path = os.environ.get("MCPVP_REPLAY_NPZ", "data/human2.npz")
            if not os.path.exists(path):
                path = "data/human.npz"
            d = np.load(path)
            v = d["valid"].astype(bool)
            obs = torch.from_numpy(np.ascontiguousarray(d["obs"][v])).float().to(self.dev)
            act = torch.from_numpy(np.ascontiguousarray(d["act"][v])).long().to(self.dev)
            self._bc = (obs, act)
        return self._bc

    @property
    def stage(self):
        return self.cfg["stages"][self.stage_i]

    # ------------------------------------------------------------ persistence
    def save(self, tag=None):
        state = dict(model=self.policy.state_dict(), opt=self.opt.state_dict(), scaler=self.scaler.state_dict(),
                     it=self.it, steps=self.steps, stage=self.stage_i, size=self.cfg["hidden"],
                     parameters=self.policy.n_params(), elo=self.elo, best_elo=self.best_elo,
                     pool=[p["name"] for p in self.pool], cfg=self.cfg)
        path = os.path.join(self.dir, f"{tag or f'ckpt_{self.it:07d}'}.pt")
        torch.save(state, path + ".tmp")
        os.replace(path + ".tmp", path)   # atomic: a crash mid-write never corrupts the resume point
        if tag is None:
            for old in sorted(glob.glob(os.path.join(self.dir, "ckpt_*.pt")))[:-self.cfg["checkpoint"]["keep"]]:
                os.remove(old)

    def resume(self):
        ck = sorted(glob.glob(os.path.join(self.dir, "ckpt_*.pt")))
        if not ck:
            return
        s = torch.load(ck[-1], map_location=self.dev, weights_only=False)
        state, widened = fit_obs(s["model"])
        self.policy.load_state_dict(state)
        if not widened and "opt" in s:   # the saved optimizer moments have the old input width
            self.opt.load_state_dict(s["opt"])
            self.scaler.load_state_dict(s["scaler"])
        self.it, self.steps, self.stage_i = s["it"], s["steps"], s["stage"]
        self.elo, self.best_elo = {**self.elo, **s["elo"]}, s["best_elo"]
        for name in s["pool"]:
            f = os.path.join(self.dir, "pool", name + ".pt")
            if os.path.exists(f):
                self.pool.append(dict(name=name, state=fit_obs(torch.load(f, map_location=self.dev))[0]))
        print(f"resumed {ck[-1]} it={self.it} steps={self.steps} stage={self.stage['name']}", flush=True)

    def snapshot(self):
        name = f"snap_{self.it:07d}"
        state = copy.deepcopy(self.policy.state_dict())
        torch.save(state, os.path.join(self.dir, "pool", name + ".pt"))
        self.pool.append(dict(name=name, state=state))
        self.elo[name] = self.elo["learner"]
        champs = [p for p in self.pool if p["name"].startswith("champ_")]
        while len(self.pool) > self.cfg["pool"]["size"] + len(champs):
            # Keep the oldest and newest; thin the middle so the pool spans the whole history.
            i = int(self.rng.integers(1, len(self.pool) - 1))
            if self.pool[i]["name"].startswith("champ_"):
                continue
            drop = self.pool.pop(i)
            os.remove(os.path.join(self.dir, "pool", drop["name"] + ".pt"))

    # ---------------------------------------------------------------- acting
    @torch.no_grad()
    def infer(self, net, obs_np, greedy=False):
        obs = torch.from_numpy(obs_np).to(self.dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            a, logp = net.act(obs, greedy)
            v = net.value(obs)
        return a.cpu().numpy(), logp.cpu().numpy(), v.cpu().numpy()

    def arch_of(self, state):
        """Hidden-layer widths of a saved state dict, so foreign-generation checkpoints can join the pool."""
        widths = [state[f"actor.{i}.weight"].shape[0] for i in range(0, 40, 3)
                  if f"actor.{i}.weight" in state and state[f"actor.{i}.weight"].dim() == 2]
        return tuple(widths[:-1])

    def net_for(self, state):
        key = self.arch_of(state)
        if key not in self._opp_nets:
            self._opp_nets[key] = Policy(key).to(self.dev).eval()
        return self._opp_nets[key]

    def opponent_actions(self, obs, groups, pool_pick, act):
        if "pool" in groups and len(groups["pool"]):
            for part, snap in zip(np.array_split(groups["pool"], len(pool_pick)), pool_pick):
                if len(part):
                    net = self.net_for(snap["state"])
                    net.load_state_dict(snap["state"])
                    act[part, 1] = self.infer(net, obs[part, 1])[0]

    # -------------------------------------------------------------- training
    def iteration(self):
        cfg, p, env = self.cfg, self.cfg["ppo"], self.env
        n, T = env.n, cfg["rollout"]
        groups = split_envs(n, self.stage["opponents"], bool(self.pool))
        mirror = groups.get("mirror", np.arange(0))
        k = min(cfg["pool"]["per_iter"], len(self.pool))
        champs = [p for p in self.pool if p["name"].startswith("champ_")]
        regular = [p for p in self.pool if not p["name"].startswith("champ_")]
        k = min(cfg["pool"]["per_iter"], len(regular))
        # champion duplication factor: how many times each champion enters the pick list.
        # raising it concentrates pressure on the strongest opponents without touching the mix.
        dup = int(cfg["pool"].get("champ_dup", 2))
        pool_pick = [regular[i] for i in self.rng.choice(len(regular), k, replace=False)] if k else []
        pool_pick = champs * dup + pool_pick   # champions first: the pool slice fights the best opponents we have
        kind = np.full(n, -1, np.int8)
        for i, b in enumerate(BOTS):
            kind[groups.get(b, np.arange(0))] = i
        env.set_kinds(kind)   # workers drive the scripted opponents themselves
        # Only opponents that are not learning from the fight may be given an unfair edge.
        ec = EdgeCfg(**cfg.get("edge", {}))
        edge = np.where(self.rng.random(n) < ec.share, EDGE_REACH, 0).astype(np.int8)
        edge[(edge > 0) & (kind >= 0) & (self.rng.random(n) < ec.raw_share)] = EDGE_RAW
        edge[mirror] = 0
        env.set_edge(edge)
        valid = np.zeros((n, 2), bool)
        valid[:, 0] = True
        valid[mirror, 1] = True
        B = dict(obs=np.zeros((T, n, 2, OBS_DIM), np.float32), act=np.zeros((T, n, 2, len(ACTION_DIMS)), np.int64),
                 logp=np.zeros((T, n, 2), np.float32), val=np.zeros((T + 1, n, 2), np.float32),
                 rew=np.zeros((T, n, 2), np.float32), done=np.zeros((T, n), bool), osw=np.zeros((T, n, 2), np.float32))
        st = dict(ep=0, win=0, loss=0, len=0, hits=0, crit=0, sprint_hit=0, swing=0, c_hit=0,
                  close_ticks=0, close_swing=0, sneak=0, block=0, turn=0.0,
                  runs=0, run_hits=0, long_hits=0, opp_runs=0, opp_run_hits=0)
        # A combo is a run of hits landed with no hit taken in between.
        run = np.zeros((n, 2), np.int64)
        prev_act = np.zeros((n, 2, len(ACTION_DIMS)), np.int64)
        self.policy.eval()
        t0 = time.time()

        def learner_forward(obs):
            a = np.zeros((n, 2, len(ACTION_DIMS)), np.int64)
            lp, v = np.zeros((n, 2), np.float32), np.zeros((n, 2), np.float32)
            batch = np.concatenate([obs[:, 0], obs[mirror, 1]])
            aa, ll, vv = self.infer(self.policy, batch)
            a[:, 0], lp[:, 0], v[:, 0] = aa[:n], ll[:n], vv[:n]
            a[mirror, 1], lp[mirror, 1], v[mirror, 1] = aa[n:], ll[n:], vv[n:]
            return a, lp, v

        for t in range(T):
            obs = env.obs()
            act, lp, v = learner_forward(obs)
            self.opponent_actions(obs, groups, pool_pick, act)
            rew, done, info = env.step(act)
            B["obs"][t], B["act"][t], B["logp"][t], B["val"][t], B["rew"][t], B["done"][t] = obs, act, lp, v, rew, done
            B["osw"][t] = info["swing"]
            d = info["done"]
            st["ep"] += int(d.sum())
            st["win"] += int((info["winner"][d] == 0).sum())
            st["loss"] += int((info["winner"][d] == 1).sum())
            st["len"] += int(info["length"][d].sum())
            st["sneak"] += int((act[:, 0, 4] != prev_act[:, 0, 4]).sum())
            st["block"] += int((act[:, 0, 6] != prev_act[:, 0, 6]).sum())
            st["turn"] += float(np.abs(obs[:, 0, 40]).sum())
            prev_act = act
            hit = info["hit"]
            run += hit
            ended = (hit[:, ::-1] | d[:, None]) & (run > 0)
            for side, pre in ((0, ""), (1, "opp_")):
                e = ended[:, side]
                st[pre + "runs"] += int(e.sum())
                st[pre + "run_hits"] += int(run[e, side].sum())
            st["long_hits"] += int(run[ended[:, 0] & (run[:, 0] >= COMBO_HITS), 0].sum())
            run[ended] = 0
            for key in ("hit", "crit", "sprint_hit", "swing", "c_hit"):
                st[{"hit": "hits"}.get(key, key)] += int(info[key][:, 0].sum())
            st["close_ticks"] += int(info["close"][:, 0].sum())
            st["close_swing"] += int((info["swing"][:, 0] & info["close"][:, 0]).sum())
        B["val"][T] = learner_forward(env.obs())[2]
        t_col = time.time() - t0
        # GAE; an env's `done` ends the episode for both sides.
        adv = np.zeros((T, n, 2), np.float32)
        last = np.zeros((n, 2), np.float32)
        for t in reversed(range(T)):
            nd = (~B["done"][t])[:, None].astype(np.float32)
            delta = B["rew"][t] + p["gamma"] * B["val"][t + 1] * nd - B["val"][t]
            last = delta + p["gamma"] * p["lam"] * nd * last
            adv[t] = last
        ret = adv + B["val"][:T]
        m = np.broadcast_to(valid, (T, n, 2))
        to = lambda x: torch.from_numpy(np.ascontiguousarray(x[m])).to(self.dev)
        # Auxiliary labels: will the opponent start a swing within the next H ticks?
        # A training-only prediction task that forces the trunk to read the swing telegraph.
        H = int(self.cfg.get("aux_horizon", 5))
        lab = np.zeros((T, n, 2), np.float32)
        for side in (0, 1):
            opp = B["osw"][:, :, 1 - side]
            fut = np.zeros_like(opp)
            for kk in range(1, H + 1):
                if kk < T:
                    fut[:-kk] += opp[kk:]
            lab[:, :, side] = (fut > 0)
        obs_t, act_t, logp_t, adv_t, ret_t = to(B["obs"]), to(B["act"]), to(B["logp"]), to(adv), to(ret)
        aux_l = to(lab) if self.aux_coef > 0 else None
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        N = obs_t.shape[0]
        self.policy.train()
        t1 = time.time()
        bc_coef = float(self.cfg.get("bc_coef", 0.0))
        bc_batch = int(self.cfg.get("bc_batch", 1024))
        agg = dict(pl=0.0, vl=0.0, ent=0.0, kl=0.0, clipfrac=0.0, bc=0.0, aux=0.0)
        nb = 0
        for _ in range(p["epochs"]):
            perm = torch.randperm(N, device=self.dev)
            for i in range(0, N, p["minibatch"]):
                j = perm[i:i + p["minibatch"]]
                with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
                    logp, ent, val = self.policy.evaluate(obs_t[j], act_t[j])
                ratio = (logp - logp_t[j]).exp()
                pl = -torch.min(ratio * adv_t[j], ratio.clamp(1 - p["clip"], 1 + p["clip"]) * adv_t[j]).mean()
                vl = 0.5 * (val - ret_t[j]).pow(2).mean()
                loss = pl + p["vf_coef"] * vl - p["ent_coef"] * ent.mean()
                if self.aux_coef > 0:
                    h = self._aux_tap.get("h")
                    if h is not None and h.shape[0] == obs_t[j].shape[0]:
                        logits = self.aux_head(h.float()).squeeze(-1)
                        auxl = torch.nn.functional.binary_cross_entropy_with_logits(logits, aux_l[j])
                        loss = loss + self.aux_coef * auxl
                        agg["aux"] += float(auxl.detach())
                if bc_coef > 0:
                    obs_h, act_h = self.bc_data()
                    bi = torch.randint(0, obs_h.shape[0], (bc_batch,), device=self.dev)
                    ds_h = self.policy.dists(obs_h[bi])
                    nll = 0
                    for di in BC_DIMS:
                        nll = nll - ds_h[di].log_prob(act_h[bi, di]).mean()
                    loss = loss + bc_coef * nll
                    agg["bc"] += float(nll.detach())
                self.opt.zero_grad(set_to_none=True)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.opt)
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), p["max_grad_norm"])
                if self.aux_coef > 0:
                    self.scaler.unscale_(self.aux_opt)   # aux head grads share the scaled backward
                self.scaler.step(self.opt)
                if self.aux_coef > 0:
                    self.aux_opt.step()
                    self.aux_opt.zero_grad(set_to_none=True)
                self.scaler.update()
                agg["pl"] += pl.item(); agg["vl"] += vl.item(); agg["ent"] += ent.mean().item()
                agg["kl"] += (logp_t[j] - logp).mean().item()
                agg["clipfrac"] += ((ratio - 1).abs() > p["clip"]).float().mean().item()
                nb += 1
        t_opt = time.time() - t1
        self.it += 1
        self.steps += N
        ep = max(st["ep"], 1)
        var_ret = float(np.var(ret[m]))
        return dict(it=self.it, steps=self.steps, stage=self.stage["name"],
                    collect_sps=int(N / t_col), consume_sps=int(N * p["epochs"] / t_opt),
                    overall_sps=int(N / (t_col + t_opt)),
                    reward_mean=float(B["rew"][m].mean()), episodes=st["ep"],
                    train_win=st["win"] / ep, train_loss=st["loss"] / ep, ep_len=st["len"] / ep,
                    hits_per_ep=st["hits"] / ep, accuracy=st["hits"] / max(st["swing"], 1),
                    cps=st["swing"] / (T * n) * 20.0,
                    close_cps=st["close_swing"] / max(st["close_ticks"], 1) * 20.0,
                    close_share=st["close_ticks"] / (T * n),
                    connect_rate=st["c_hit"] / max(st["swing"], 1),
                    sneak_toggles_per_s=st["sneak"] / (T * n) * 20.0,
                    block_toggles_per_s=st["block"] / (T * n) * 20.0, turn_rate=st["turn"] / (T * n), crit_rate=st["crit"] / max(st["hits"], 1),
                    combo_len=st["run_hits"] / max(st["runs"], 1),
                    combo_taken_len=st["opp_run_hits"] / max(st["opp_runs"], 1),
                    combo_share=st["long_hits"] / max(st["run_hits"], 1),
                    sprint_hit_rate=st["sprint_hit"] / max(st["hits"], 1),
                    explained_var=1.0 - float(np.var((ret - B["val"][:T])[m])) / (var_ret + 1e-8),
                    **{k_: v_ / nb for k_, v_ in agg.items()})

    # ------------------------------------------------------------ evaluation
    def play(self, opp, n_games_env, seed, stage=None):
        """Learner (side 0) vs `opp` (bot name or snapshot dict) on held-out seeds. Returns win/draw/loss fractions."""
        ev = self.cfg["eval"]
        env = make_env(self.cfg, stage or self.stage, n_games_env, seed)
        rng = np.random.default_rng(seed)
        res = np.full(env.n, -2)
        opp_net = self.opp_net
        if not isinstance(opp, str):
            opp_net = self.net_for(opp["state"])
            opp_net.load_state_dict(opp["state"])
        for _ in range(ev["max_ticks"]):
            obs = env.obs()
            act = np.zeros((env.n, 2, len(ACTION_DIMS)), np.int64)
            act[:, 0] = self.infer(self.policy, obs[:, 0])[0]
            act[:, 1] = bot_actions(opp, env, 1, rng) if isinstance(opp, str) else self.infer(opp_net, obs[:, 1])[0]
            _, done, info = env.step(act)
            first = done & (res == -2)
            res[first] = info["winner"][first]
            if (res != -2).all():
                break
        fin = res != -2
        return float((res[fin] == 0).mean()), float((res[fin] == -1).mean()), float((res[fin] == 1).mean())

    def evaluate(self):
        ev = self.cfg["eval"]
        self.policy.eval()
        out, opps = {}, list(BOTS)
        k = min(4, len(self.pool))
        if k:
            opps += [self.pool[i] for i in sorted(self.rng.choice(len(self.pool), k, replace=False))]
        deltas = {}
        for i, o in enumerate(opps):
            name = o if isinstance(o, str) else o["name"]
            w, d, l = self.play(o, ev["n_envs"], ev["seed"] + i)
            out[name] = dict(win=w, draw=d, loss=l)
            score = w + 0.5 * d
            exp = 1.0 / (1.0 + 10 ** ((self.elo[name] - self.elo["learner"]) / 400.0))
            deltas[name] = ELO_K * (score - exp)
        for name, dlt in deltas.items():
            self.elo["learner"] += dlt
            self.elo[name] -= dlt
        return out

    def run(self):
        cfg = self.cfg
        log = open(os.path.join(self.dir, "metrics.jsonl"), "a")
        while self.steps < cfg["total_steps"]:
            m = self.iteration()
            if self.it % cfg["pool"]["snapshot_every"] == 0:
                self.snapshot()
            if self.it % cfg["eval"]["every"] == 0:
                res = self.evaluate()
                m["eval"], m["elo"] = res, round(self.elo["learner"], 1)
                if self.elo["learner"] > self.best_elo:
                    self.best_elo = self.elo["learner"]
                    self.save("best")
                pr = self.stage.get("promote")
                if pr and res[pr["vs"]]["win"] >= pr["win_rate"]:
                    self.stage_i += 1
                    m["promoted_to"] = self.stage["name"]
                    self.env.configure(self.stage, 1000 * self.stage_i + self.it)
            if self.it % cfg["checkpoint"]["every"] == 0:
                self.save()
            log.write(json.dumps(m) + "\n")
            log.flush()
            if self.it % 5 == 0 or "eval" in m:
                keys = ("it", "steps", "stage", "overall_sps", "train_win", "ep_len", "hits_per_ep", "accuracy", "cps", "close_cps", "close_share", "connect_rate", "combo_len", "combo_taken_len", "combo_share", "sneak_toggles_per_s", "block_toggles_per_s", "ent", "kl", "bc")
                print(" ".join(f"{k}={m[k]:.3g}" if isinstance(m[k], float) else f"{k}={m[k]}" for k in keys), flush=True)
                if "eval" in m:
                    print("  eval", {k: round(v["win"], 3) for k, v in m["eval"].items()}, "elo", m["elo"], m.get("promoted_to", ""), flush=True)
        self.save()
        self.env.close()


def apply_overrides(cfg, overrides):
    """Apply `a.b=value` command-line overrides inside nested config dictionaries."""
    for kv in overrides:
        k, v = kv.split("=", 1)
        node = cfg
        parts = k.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValueError(f"config override {k!r} crosses a non-table value")
        node[parts[-1]] = yaml.safe_load(v)
    return cfg



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/duel.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. n_envs=256 total_steps=1e6")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    apply_overrides(cfg, a.set)
    cfg["total_steps"] = float(cfg["total_steps"])
    os.makedirs(cfg["run_dir"], exist_ok=True)
    Trainer(cfg).run()


if __name__ == "__main__":
    main()

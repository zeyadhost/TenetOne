"""Multi-process DuelEnv: simulation on CPU workers, exchange through shared memory.

The learner process only touches shared arrays and one pipe byte per worker per tick,
so collection scales with cores while the GPU does batched inference.
"""
from __future__ import annotations

import multiprocessing as mp
from multiprocessing import shared_memory

import numpy as np

from mcpvp.rl.env import ACTION_DIMS, BOTS, OBS_DIM, DuelEnv, EdgeCfg, HumanCfg, RewardCfg, bot_actions
from mcpvp.sim.duel import Rules

N_ACT = len(ACTION_DIMS)


def _layout(n):
    return dict(obs=((n, 2, OBS_DIM), np.float32), act=((n, 2, N_ACT), np.int64), rew=((n, 2), np.float32),
                done=((n,), np.bool_), winner=((n,), np.int8), length=((n,), np.int64),
                hit=((n, 2), np.bool_), crit=((n, 2), np.bool_), sprint_hit=((n, 2), np.bool_),
                swing=((n, 2), np.bool_), c_hit=((n, 2), np.bool_), close=((n, 2), np.bool_),
                kind=((n,), np.int8), edge=((n,), np.int8))


def _attach(names, n):
    shms = {k: shared_memory.SharedMemory(name=v) for k, v in names.items()}
    return shms, {k: np.ndarray(s, d, buffer=shms[k].buf) for k, (s, d) in _layout(n).items()}


def fill_bots(env: DuelEnv, act, kind, rng):
    """Overwrite side-1 actions where `kind` (index into BOTS, -1 = policy driven) selects a bot."""
    for i, name in enumerate(BOTS):
        m = kind == i
        if m.any():
            act[m, 1] = bot_actions(name, env, 1, rng)[m]


def _worker(conn, names, n_total, lo, hi, env_kw, seed):
    shms, A = _attach(names, n_total)
    sl = slice(lo, hi)
    rng = np.random.default_rng(seed + 7)
    env = None
    try:
        while True:
            cmd, arg = conn.recv()
            if cmd == "config":
                env = DuelEnv(hi - lo, Rules(**arg["rules"]), RewardCfg(**env_kw["reward"]), seed=seed + arg["seed"],
                              start_dist=arg.get("start_dist"), yaw_noise=arg.get("yaw_noise", 180.0),
                              max_latency=env_kw["max_latency"], human=HumanCfg(**env_kw["human"]),
                              edge=EdgeCfg(**env_kw["edge"]))
                env.edge_on = A["edge"][sl]   # a view: the learner's later choices show up here
                A["obs"][sl] = env.obs()
            elif cmd == "step":
                act = A["act"][sl].copy()
                fill_bots(env, act, A["kind"][sl], rng)
                rew, done, info = env.step(act)
                A["rew"][sl], A["done"][sl] = rew, done
                for k in ("winner", "length", "hit", "crit", "sprint_hit", "swing", "c_hit", "close"):
                    A[k][sl] = info[k]
                A["obs"][sl] = env.obs()
            elif cmd == "close":
                break
            conn.send(0)
    finally:
        for s in shms.values():
            s.close()


class VecDuelEnv:
    def __init__(self, n, workers, reward, max_latency, seed, human=None, edge=None):
        self.n = n
        self.shms = {k: shared_memory.SharedMemory(create=True, size=max(int(np.prod(s)) * np.dtype(d).itemsize, 1))
                     for k, (s, d) in _layout(n).items()}
        self.A = {k: np.ndarray(s, d, buffer=self.shms[k].buf) for k, (s, d) in _layout(n).items()}
        self.A["kind"][:] = -1
        self.A["edge"][:] = 0
        names = {k: s.name for k, s in self.shms.items()}
        ctx = mp.get_context("spawn")   # the parent holds a CUDA context; fork would share it
        bounds = np.linspace(0, n, workers + 1).astype(int)
        self.conns, self.procs = [], []
        for w in range(workers):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, daemon=True,
                            args=(b, names, n, int(bounds[w]), int(bounds[w + 1]),
                                  dict(reward=reward, max_latency=max_latency, human=human or {}, edge=edge or {}), seed + 100003 * w))
            p.start()
            self.conns.append(a)
            self.procs.append(p)

    def _all(self, msg):
        for c in self.conns:
            c.send(msg)
        for c in self.conns:
            c.recv()

    def configure(self, stage, seed):
        """`stage["mix"]`, if present, lists {share, rules} variants: each worker plays one of them,
        so a single run trains on several rule sets (walled duel and open boxing) at once."""
        mix = stage.get("mix") or [dict(share=1.0, rules=stage["rules"])]
        edges = np.cumsum([v["share"] for v in mix]) / sum(v["share"] for v in mix)
        for w, c in enumerate(self.conns):
            v = mix[int(np.searchsorted(edges, (w + 0.5) / len(self.conns)))]
            c.send(("config", dict(rules=v["rules"], start_dist=stage.get("start_dist"),
                                   yaw_noise=stage.get("yaw_noise", 180.0), seed=seed)))
        for c in self.conns:
            c.recv()

    def set_kinds(self, kind):
        self.A["kind"][:] = kind

    def set_edge(self, mask):
        """Per env: 0, EDGE_REACH or EDGE_RAW for the opponent, from its next fight on."""
        self.A["edge"][:] = mask

    def obs(self):
        return self.A["obs"].copy()

    def step(self, act):
        self.A["act"][:] = act
        self._all(("step", None))
        A = self.A
        info = {k: A[k].copy() for k in ("winner", "length", "hit", "crit", "sprint_hit", "swing", "c_hit", "close")}
        info["done"] = A["done"].copy()
        return A["rew"].copy(), info["done"], info

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except OSError:
                pass
        for p in self.procs:
            p.join(timeout=5)
        for s in self.shms.values():
            s.close()
            s.unlink()

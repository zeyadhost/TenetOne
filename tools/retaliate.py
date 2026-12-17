"""Measure how fast a checkpoint turns back into an opponent after taking a hit.

Usage: PYTHONPATH=. python tools/retaliate.py CHECKPOINT [comboer|circler|rusher]
"""
import copy
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, 'scripts')
from match import STAGES, load
from mcpvp.rl.env import ACTION_DIMS, bot_actions
from mcpvp.rl.train import make_env


def measure(path, kind="comboer", games=256, ticks=600):
    dev='cuda' if __import__('torch').cuda.is_available() else 'cpu' if torch.cuda.is_available() else 'cpu'
    net, ck = load(path, dev)
    cfg = ck['cfg']
    cfg['stages'] = yaml.safe_load(open(STAGES))['stages']
    st = copy.deepcopy(next(s for s in cfg['stages'] if s['name'] == 'boxing'))
    st['rules'].update(hits_to_win=100, max_ticks=1200)
    env = make_env(cfg, st, games, 555)
    rng = np.random.default_rng(1)

    @torch.no_grad()
    def choose(o):
        return net.act(torch.from_numpy(o).to(dev))[0].cpu().numpy()

    age = np.full(games, -1, np.int32)
    got_connect = np.zeros(games, bool)
    got_hit = np.zeros(games, bool)
    taken_yaws, later_yaws, connect_t, hit_t = [], [], [], []
    expired = 0
    episodes = 0
    retaken = 0
    for t in range(ticks):
        obs = env.obs()
        act = np.zeros((games, 2, len(ACTION_DIMS)), np.int64)
        act[:, 0] = choose(obs[:, 0])
        act[:, 1] = bot_actions(kind, env, 1, rng)
        yaw_before = np.abs(env.yaw_err[:, 0]).copy()
        _, _, info = env.step(act)

        active = age >= 0
        age[active] += 1
        connect = active & ~got_connect & info['c_hit'][:, 0]
        hit = active & ~got_hit & info['hit'][:, 0]
        connect_t += list(age[connect])
        hit_t += list(age[hit])
        got_connect |= connect
        got_hit |= hit
        at5 = active & (age == 5)
        later_yaws += list(yaw_before[at5])
        old = active & (age > 30)
        expired += int((old & ~got_connect).sum())
        age[old] = -1
        got_connect[old] = got_hit[old] = False

        took = info['hit'][:, 1] & ~info['done']
        retaken += int((took & (age >= 0)).sum())
        episodes += int(took.sum())
        age[took] = 0
        got_connect[took] = got_hit[took] = False
        taken_yaws += list(yaw_before[took])

    taken = episodes
    ct, ht = np.array(connect_t), np.array(hit_t)
    ty, ly = np.array(taken_yaws), np.array(later_yaws)

    def share(a, limit):
        return round(float((a <= limit).sum() / max(taken, 1)), 3)

    print(path, kind,
          'taken', taken,
          'connect median', round(float(np.median(ct)), 1) if len(ct) else None,
          'within10/20', share(ct, 10), share(ct, 20),
          'hit median', round(float(np.median(ht)), 1) if len(ht) else None,
          'within10/20', share(ht, 10), share(ht, 20),
          'yaw taken med/p90', round(float(np.median(ty)), 1) if len(ty) else None,
          round(float(np.percentile(ty, 90)), 1) if len(ty) else None,
          'yaw +5t med/p90', round(float(np.median(ly)), 1) if len(ly) else None,
          round(float(np.percentile(ly, 90)), 1) if len(ly) else None,
          'expired_no_connect', expired, 'retaken', retaken)


if __name__ == '__main__':
    measure(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'comboer')

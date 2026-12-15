"""Play one checkpoint against another (or a scripted bot) in the simulator and report
win rate and combo numbers. Both sides get the same hand limits, taken from A's config.

    python scripts/match.py --a runs/duel_human_large/best.pt --b runs/duel_human/best.pt
    python scripts/match.py --a runs/duel_human/best.pt --b strafer
"""
import argparse
import json
import os

import numpy as np
import torch
import yaml

from mcpvp.rl.env import ACTION_DIMS, BOTS, EDGE_RAW, EDGE_REACH, EdgeCfg, bot_actions
from mcpvp.rl.model import Policy, fit_obs
from mcpvp.rl.train import COMBO_HITS, make_env

GAMES = 2048
STAGES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "duel.yaml")
SEED = 90210          # not used by training or its evaluation


def load(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    state, _ = fit_obs(ck["model"])
    # 2-D weights are the linear layers; the last one is the action head.
    hidden = [v.shape[0] for k, v in state.items() if k.startswith("actor.") and k.endswith(".weight") and v.ndim == 2][:-1]
    net = Policy(hidden).to(dev).eval()
    net.load_state_dict(state)
    return net, ck


def match(a, b, cfg, games=GAMES, seed=SEED, dev="cuda", reach=0.0, raw=False, stage="league"):
    """`a`: Policy; `b`: Policy or bot name. Stats are from A's side.

    `reach` and `raw` give B extra reach and remove its hand and eye limits.
    """
    stage = next(st for st in cfg["stages"] if st["name"] == stage)
    env = make_env(cfg, stage, games, seed)
    if reach or raw:
        env.edge = EdgeCfg(reach=(reach, reach))
        env.edge_on[:] = EDGE_RAW if raw else EDGE_REACH
        env._reset(np.ones(games, bool))
        env._geom()
        env.prev_dist = env.dist.copy()
    rng = np.random.default_rng(seed)
    res = np.full(games, -2)
    run = np.zeros((games, 2), np.int64)
    st = dict(runs=[0, 0], hits=[0, 0], long=[0, 0], best=[0, 0])

    @torch.no_grad()
    def choose(net, obs):
        return net.act(torch.from_numpy(obs).to(dev))[0].cpu().numpy()

    for _ in range(stage["rules"].get("max_ticks", 1200) + 1):
        obs = env.obs()
        act = np.zeros((games, 2, len(ACTION_DIMS)), np.int64)
        act[:, 0] = choose(a, obs[:, 0])
        act[:, 1] = bot_actions(b, env, 1, rng) if isinstance(b, str) else choose(b, obs[:, 1])
        _, done, info = env.step(act)
        live = (res == -2)[:, None]          # only each env's first game counts
        hit = info["hit"] & live
        run += hit
        ended = (hit[:, ::-1] | (done[:, None] & live)) & (run > 0)
        for s in (0, 1):
            e = ended[:, s]
            st["runs"][s] += int(e.sum())
            st["hits"][s] += int(run[e, s].sum())
            st["long"][s] += int(run[e & (run[:, s] >= COMBO_HITS), s].sum())
            st["best"][s] = max(st["best"][s], int(run[:, s].max()))
        run[ended] = 0
        first = done & (res == -2)
        res[first] = info["winner"][first]
        if (res != -2).all():
            break
    side = lambda s: dict(combo_len=round(st["hits"][s] / max(st["runs"][s], 1), 2),
                          combo_share=round(st["long"][s] / max(st["hits"][s], 1), 3),
                          longest=st["best"][s], hits_per_game=round(st["hits"][s] / games, 1))
    return dict(games=games, win=round(float((res == 0).mean()), 3), loss=round(float((res == 1).mean()), 3),
                draw=round(float((res < 0).mean()), 3), a=side(0), b=side(1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True, help="checkpoint path or one of: " + ", ".join(BOTS))
    ap.add_argument("--games", type=int, default=GAMES)
    ap.add_argument("--set", nargs="*", default=[], metavar="human.KEY=VALUE",
                    help="override hand limits for this match, e.g. human.reaction=1")
    ap.add_argument("--b-reach", type=float, default=0.0, help="extra reach for B, blocks (simulator only)")
    ap.add_argument("--b-raw", action="store_true", help="B plays without hand and eye limits")
    ap.add_argument("--stage", default="league", help="rules to play under: a stage name from configs/duel.yaml")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net_a, ck = load(a.a, dev)
    cfg = ck["cfg"]
    # Checkpoints carry the stages they trained with; newer modes come from the config file.
    cfg["stages"] = yaml.safe_load(open(STAGES))["stages"]
    for kv in a.set:
        k, v = kv.split("=")
        cfg["human"][k.removeprefix("human.")] = json.loads(v)
    net_b = a.b if a.b in BOTS else load(a.b, dev)[0]
    print(json.dumps(match(net_a, net_b, cfg, a.games, dev=dev, reach=a.b_reach, raw=a.b_raw, stage=a.stage)))


if __name__ == "__main__":
    main()

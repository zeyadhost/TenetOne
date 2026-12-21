"""Hit-chain analysis in live cross-generation matches: after a hit lands, who
lands the next hit within 8 ticks? Combo construction measured directly.
Usage: hitchain.py CKPT_A CKPT_B [ticks]"""
import sys, copy, numpy as np, torch, yaml
sys.path.insert(0, 'scripts')
from match import load, STAGES
from mcpvp.rl.train import make_env
from mcpvp.rl.env import ACTION_DIMS

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
na, ca = load(sys.argv[1], dev)
nb, cb = load(sys.argv[2], dev)
cfg = ca['cfg']; cfg['stages'] = yaml.safe_load(open(STAGES))['stages']
st = copy.deepcopy(next(s for s in cfg['stages'] if s['name'] == 'boxing')); st['rules'].update(hits_to_win=25, max_ticks=2400)
N = 48
env = make_env(cfg, st, N, 999)
ticks = int(sys.argv[3]) if len(sys.argv) > 3 else 2400
H = np.zeros((ticks, N, 2), dtype=bool)
wins = np.zeros(3)
for t in range(ticks):
    o = env.obs()
    act = np.zeros((N, 2, len(ACTION_DIMS)), np.int64)
    with torch.no_grad():
        act[:, 0] = na.act(torch.from_numpy(o[:, 0]).to(dev))[0].cpu().numpy()
        act[:, 1] = nb.act(torch.from_numpy(o[:, 1]).to(dev))[0].cpu().numpy()
    _, d, info = env.step(act)
    H[t] = info['hit'].astype(bool)
    if 'win' in info:
        for e in np.where(d)[0]:
            w = info['win'][e]
            wins[0 if w[0] > 0 else (1 if w[1] > 0 else 2)] += 1
# analysis: sequences of hits per env per side; episode boundaries ignored (rare at 25-hit length vs 2400 ticks)
res = {}
for s in (0, 1):
    own_follow = 0   # hit by s followed within 8t by another hit by s
    stolen = 0       # hit by s answered within 8t by hit from other side
    total = 0
    chain_lens = []
    for e in range(N):
        hs = np.where(H[:, e, s])[0]
        ho = np.where(H[:, e, 1 - s])[0]
        for t0 in hs:
            total += 1
            nxt_own = hs[(hs >= t0 + 9) & (hs <= t0 + 21)]
            nxt_opp = ho[(ho >= t0 + 9) & (ho <= t0 + 21)]
            if len(nxt_own) and (not len(nxt_opp) or nxt_own[0] < nxt_opp[0]):
                own_follow += 1
            elif len(nxt_opp):
                stolen += 1
        # chain lengths: consecutive own hits with gaps <=8 uninterrupted by opponent
        cur = 0
        events = sorted([(t0, 'o') for t0 in hs] + [(t0, 'x') for t0 in ho])
        prev_ot = -100
        for t0, k in events:
            if k == 'o':
                if 0 < t0 - prev_ot <= 21:
                    cur += 1
                else:
                    if cur: chain_lens.append(cur)
                    cur = 1
                prev_ot = t0
            else:
                if cur: chain_lens.append(cur)
                cur = 0
                prev_ot = -100
        if cur: chain_lens.append(cur)
    ch = np.array(chain_lens) if chain_lens else np.zeros(1)
    res[s] = dict(conv=own_follow / max(own_follow + stolen, 1), mean=ch.mean(), p90=float(np.percentile(ch, 90)), total=total)
ra, rb = res[0], res[1]
print(f"A={sys.argv[1].split('/')[-1]}: chain-conv {ra['conv']:.3f} mean {ra['mean']:.2f} p90 {ra['p90']:.0f} hits {ra['total']}")
print(f"B={sys.argv[2].split('/')[-1]}: chain-conv {rb['conv']:.3f} mean {rb['mean']:.2f} p90 {rb['p90']:.0f} hits {rb['total']}")
print(f"wins a/b/d {int(wins[0])}/{int(wins[1])}/{int(wins[2])}")

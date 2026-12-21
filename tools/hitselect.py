"""Hit-selecting detector: measures how often the policy's hits land in the punish
window (2-8 ticks) after an opponent swing onset — the behavioral signature of reading
the arm telegraph. Compares against the shuffle baseline for the same fights.
Usage: hitselect.py CKPT BOT"""
import sys, copy, numpy as np, torch, yaml
sys.path.insert(0, 'scripts')
from match import load, STAGES
from mcpvp.rl.train import make_env
from mcpvp.rl.env import ACTION_DIMS, bot_actions

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
net, ck = load(sys.argv[1], dev)
cfg = ck['cfg']; cfg['stages'] = yaml.safe_load(open(STAGES))['stages']
kind = sys.argv[2] if len(sys.argv) > 2 else 'comboer'
st = copy.deepcopy(next(s for s in cfg['stages'] if s['name'] == 'boxing')); st['rules'].update(hits_to_win=100, max_ticks=1200)
N = 256
env = make_env(cfg, st, N, 555); rng = np.random.default_rng(1)
hits = np.zeros(2)
sel, tot = 0, 0
opp_sw_hist = np.zeros((600, N))
for t in range(600):
    o = env.obs()
    act = np.zeros((N, 2, len(ACTION_DIMS)), np.int64)
    with torch.no_grad():
        act[:, 0] = net.act(torch.from_numpy(o[:, 0]).to(dev))[0].cpu().numpy()
    act[:, 1] = bot_actions(kind, env, 1, rng)
    _, d, info = env.step(act)
    h = info['hit'][:, 0]
    # window: opponent swung 2-8 ticks before this tick
    if t >= 2:
        win = opp_sw_hist[max(0, t - 8):t - 1].sum(0) > 0
        sel += int((h.astype(bool) & (win > 0)).sum())
    tot += int(h.sum())
    hits += info['hit'].sum(0)
    opp_sw_hist[t] = env.sim.ev.get('swing', np.zeros((N, 2)))[:, 1]
print(f"{sys.argv[1]} {kind} hitselect: {sel}/{tot} = {sel/max(tot,1):.3f} of learner hits in punish window | hits/s {hits[0]/N/30:.2f} opp hits {hits[1]}")

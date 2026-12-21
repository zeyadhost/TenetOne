"""Defensive conversion: how often opponent swings connect on the learner.
Lower conversion = better defense. Compares checkpoints on the same scripted bot.
Usage: defconv.py CKPT BOT"""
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
N = 96
env = make_env(cfg, st, N, 555); rng = np.random.default_rng(1)
sw_prev = np.zeros(N)
onsets = 0; taken = 0; learner_hits = 0
dist_at_onset = []
for t in range(600):
    o = env.obs()
    act = np.zeros((N, 2, len(ACTION_DIMS)), np.int64)
    with torch.no_grad():
        act[:, 0] = net.act(torch.from_numpy(o[:, 0]).to(dev))[0].cpu().numpy()
    act[:, 1] = bot_actions(kind, env, 1, rng)
    _, d, info = env.step(act)
    sw = env.sim.ev.get('swing', np.zeros((N, 2)))[:, 1]
    onset = (sw > 0) & (sw_prev == 0)
    onsets += int(onset.sum())
    if onset.any():
        dx = env.sim.pos[:, 0, 0] - env.sim.pos[:, 1, 0]
        dz = env.sim.pos[:, 0, 2] - env.sim.pos[:, 1, 2]
        dist = np.sqrt(dx**2 + dz**2)
        dist_at_onset += list(dist[onset])
    sw_prev = sw
    taken += int(info['hit'][:, 1].sum())
    learner_hits += int(info['hit'][:, 0].sum())
da = np.array(dist_at_onset) if dist_at_onset else np.zeros(1)
print(f"{sys.argv[1].split('/')[-1]} vs {kind}: opp swing->hit conversion {taken/max(onsets,1):.3f} (hits taken {taken} / onsets {onsets}) | dist-at-onset med {np.median(da):.2f} p25 {np.percentile(da,25):.2f} | learner hits/s {learner_hits/N/30:.2f}")

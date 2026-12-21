"""Live-exchange diagnostic: two checkpoints fight; measure per-side swing->hit
conversion, distance at swing onset, and hit rate. The gap that scripted-bot
probes cannot see lives here.
Usage: livegap.py CKPT_A CKPT_B [games_ticks]"""
import sys, copy, numpy as np, torch, yaml
sys.path.insert(0, 'scripts')
from match import load, STAGES
from mcpvp.rl.train import make_env
from mcpvp.rl.env import ACTION_DIMS

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
na, ca = load(sys.argv[1], dev)
nb, cb = load(sys.argv[2], dev)
cfg = ca['cfg']; cfg['stages'] = yaml.safe_load(open(STAGES))['stages']
st = copy.deepcopy(next(s for s in cfg['stages'] if s['name'] == 'boxing')); st['rules'].update(hits_to_win=100, max_ticks=1200)
N = 64
env = make_env(cfg, st, N, 777)
stats = {s: dict(onsets=0, taken=0, hits=0, dists=[], air_onset=0) for s in (0, 1)}
sw_prev = np.zeros((N, 2))
wins = np.zeros(3)  # a, b, draw
ticks = int(sys.argv[3]) if len(sys.argv) > 3 else 1200
eps_done = 0
for t in range(ticks):
    o = env.obs()
    act = np.zeros((N, 2, len(ACTION_DIMS)), np.int64)
    with torch.no_grad():
        oa = torch.from_numpy(o[:, 0]).to(dev)
        if '--blinda' in sys.argv:
            oa = oa.clone(); oa[:, 64:69] = 0.0
        act[:, 0] = na.act(oa)[0].cpu().numpy()
        act[:, 1] = nb.act(torch.from_numpy(o[:, 1]).to(dev))[0].cpu().numpy()
    _, d, info = env.step(act)
    sw = env.sim.ev.get('swing', np.zeros((N, 2)))
    dx = env.sim.pos[:, 0, 0] - env.sim.pos[:, 1, 0]
    dz = env.sim.pos[:, 0, 2] - env.sim.pos[:, 1, 2]
    dist = np.sqrt(dx**2 + dz**2)
    for s in (0, 1):
        onset = (sw[:, s] > 0) & (sw_prev[:, s] == 0)
        stats[s]['onsets'] += int(onset.sum())
        stats[s]['dists'] += list(dist[onset])
        if 'jump' in env.sim.ev:
            pass
        stats[s]['taken'] += int(info['hit'][:, 1 - s].sum())
        stats[s]['hits'] += int(info['hit'][:, s].sum())
    sw_prev = sw
    wins[0] += int((d & (info.get('win', np.zeros((N, 2)))[:, 0] > 0)).sum()) if 'win' in info else 0
out = {}
for s, tag in ((0, 'A'), (1, 'B')):
    x = stats[s]
    conv = x['hits'] / max(x['onsets'], 1)
    da = np.array(x['dists']) if x['dists'] else np.zeros(1)
    out[tag] = dict(conv=round(conv, 3), hits_per_s=round(x['hits'] / N / (ticks / 20), 2), dist_med=round(float(np.median(da)), 2))
print(f"A={sys.argv[1].split('/')[-1]} {out['A']}  B={sys.argv[2].split('/')[-1]} {out['B']}  (conv = own swings landing / own swings)")

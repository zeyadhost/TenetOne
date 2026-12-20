"""Telegraph ablation: probe a checkpoint normally, then with the swing-telegraph
observation columns zeroed. The delta is what the new eye is worth.
Usage: ablate.py CKPT BOT"""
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

def run(zero_telegraph):
    env = make_env(cfg, st, 256, 555); rng = np.random.default_rng(1)
    hits = np.zeros(2)
    for t in range(600):
        o = env.obs()
        if zero_telegraph:
            o = o.copy(); o[:, :, 64:69] = 0.0
        act = np.zeros((256, 2, len(ACTION_DIMS)), np.int64)
        with torch.no_grad():
            act[:, 0] = net.act(torch.from_numpy(o[:, 0]).to(dev))[0].cpu().numpy()
        act[:, 1] = bot_actions(kind, env, 1, rng)
        env.step(act)
        hits += env.sim.ev['hit'].sum(0) if hasattr(env, 'sim') else env.step_count * 0
    return hits[0] / 256 / 30, hits[1]

for zt in (False, True):
    r = run(zt)
    print(f"{sys.argv[1]} telegraph={'ZEROED' if zt else 'intact'}: hits/s {r[0]:.2f} opp hits {r[1]}")

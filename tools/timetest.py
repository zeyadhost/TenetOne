import sys,copy,numpy as np,torch,yaml
sys.path.insert(0,'scripts')
from match import load,STAGES
from mcpvp.rl.train import make_env
from mcpvp.rl.env import ACTION_DIMS
dev='cuda'; net,ck=load(sys.argv[1],dev); cfg=ck['cfg']; cfg['stages']=yaml.safe_load(open(STAGES))['stages']
st=copy.deepcopy(next(s for s in cfg['stages'] if s['name']=='boxing')); st['rules'].update(hits_to_win=100,max_ticks=2400)
N=512; env=make_env(cfg,st,N,777)
# find time columns
env.sim.t[:]=600; o=env.obs(); tc=[i for i in range(o.shape[-1]) if np.allclose(o[...,i],0.25)]; env.sim.t[:]=0; print('time cols',tc)
done_once=np.zeros(N,bool); hits=np.zeros((4,2))
@torch.no_grad()
def choose(o): return net.act(torch.from_numpy(o).to(dev))[0].cpu().numpy()
for t in range(2401):
    o=env.obs(); oa=o[:,0].copy(); ht=t if t<384 else 256+(t-256)%128; oa[:,tc]=ht/2400
    act=np.zeros((N,2,len(ACTION_DIMS)),np.int64); act[:,0]=choose(oa); act[:,1]=choose(o[:,1])
    _,d,info=env.step(act); live=~done_once
    hits[min(t//600,3)]+= (info['hit']&live[:,None]).sum(0)
    done_once|=d
    if done_once.all(): break
print('hits by 30s quarter [A frozen-time, B normal]:'); print(hits.astype(int)); print('A share',np.round(hits[:,0]/hits.sum(1),3))

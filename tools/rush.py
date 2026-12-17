import sys,copy,numpy as np,torch,yaml
sys.path.insert(0,'scripts')
from match import load,STAGES
from mcpvp.rl.train import make_env
from mcpvp.rl.env import ACTION_DIMS,bot_actions
dev='cuda' if __import__('torch').cuda.is_available() else 'cpu'; net,ck=load(sys.argv[1],dev); cfg=ck['cfg']; cfg['stages']=yaml.safe_load(open(STAGES))['stages']
kind=sys.argv[2] if len(sys.argv)>2 else 'rusher'
st=copy.deepcopy(next(s for s in cfg['stages'] if s['name']=='boxing')); st['rules'].update(hits_to_win=100,max_ticks=1200)
N=256; env=make_env(cfg,st,N,555); rng=np.random.default_rng(1)
@torch.no_grad()
def choose(o): return net.act(torch.from_numpy(o).to(dev))[0].cpu().numpy()
last=np.full(N,-1); gaps=[]; hd=[]; ae=[]; close=0; tot=0; hits=np.zeros(2)
for t in range(600):
    o=env.obs(); act=np.zeros((N,2,len(ACTION_DIMS)),np.int64); act[:,0]=choose(o[:,0]); act[:,1]=bot_actions(kind,env,1,rng)
    d0=env.dist[:,0].copy(); ye=np.abs(env.yaw_err[:,0]).copy()
    _,d,info=env.step(act); h=info['hit'][:,0]
    hits+=info['hit'].sum(0)
    g=t-last[h]; gaps+=list(g[last[h]>=0]); last[h]=t; hd+=list(d0[h]); 
    if t>40: ae+=list(ye); close+=(d0<1.5).sum(); tot+=N
gaps=np.array(gaps); print(sys.argv[1],kind,'hits/s per game',round(hits[0]/N/30,2),'opp hits',hits[1],'gap ticks median',np.median(gaps),'share<=11',round((gaps<=11).mean(),2),'p90',round(np.percentile(gaps,90),1),'share>20',round((gaps>20).mean(),3),'hit dist median',round(np.median(hd),2),'p10',round(np.percentile(hd,10),2),'body-close share',round(close/tot,3),'yaw err median',round(np.median(ae),1),'p90',round(np.percentile(ae,90),1))

#!/usr/bin/env python3
"""Decompose hit gaps against a scripted opponent: click timing, misses, range and aim.

    PYTHONPATH=. .venv/bin/python tools/gapdetail.py CHECKPOINT rusher
"""
import sys,copy,numpy as np,torch,yaml
sys.path.insert(0,'scripts');sys.path.insert(0,'.')
from match import load,STAGES
from mcpvp.rl.train import make_env
from mcpvp.rl.env import ACTION_DIMS,bot_actions
path=sys.argv[1];kind=sys.argv[2] if len(sys.argv)>2 else 'rusher'
dev='cuda';net,ck=load(path,dev);cfg=ck['cfg'];cfg['stages']=yaml.safe_load(open(STAGES))['stages']
st=copy.deepcopy(next(s for s in cfg['stages'] if s['name']=='boxing'));st['rules'].update(hits_to_win=100,max_ticks=1200)
N=256;T=600;env=make_env(cfg,st,N,557);rng=np.random.default_rng(1)
@torch.no_grad()
def choose(o):return net.act(torch.from_numpy(o).to(dev))[0].cpu().numpy()
hits=np.zeros((T,N),bool);chits=np.zeros_like(hits);swings=np.zeros_like(hits);done=np.zeros_like(hits);dist=np.zeros((T,N));yawerr=np.zeros((T,N));hrt=np.zeros((T,N))
for t in range(T):
 o=env.obs();act=np.zeros((N,2,len(ACTION_DIMS)),np.int64);act[:,0]=choose(o[:,0]);act[:,1]=bot_actions(kind,env,1,rng)
 dist[t]=env.dist[:,0];yawerr[t]=np.abs(env.yaw_err[:,0]);hrt[t]=env.sim.hrt[:,1]
 _,d,info=env.step(act);hits[t]=info['hit'][:,0];chits[t]=info['c_hit'][:,0];swings[t]=info['swing'][:,0];done[t]=d
out=[]
for e in range(N):
 ht=np.where(hits[:,e])[0]
 for a,b in zip(ht[:-1],ht[1:]):
  if done[a:b,e].any() or b-a>60:continue
  gap=b-a
  # first client-side raycast hit after the immunity window, and swings before it
  start=a+8
  ch=np.where(chits[start:b,e])[0]
  first_ch=start+ch[0] if len(ch) else None
  sw=np.where(swings[a+1:b,e])[0]
  miss_swings=len([x for x in sw if first_ch is None or a+1+x<first_ch])
  out.append(dict(gap=gap,first_ch=(first_ch-a if first_ch is not None else -1),miss_swings=miss_swings,
                  noswing=int((~swings[a+1:b,e]).sum()),dist=dist[first_ch,e] if first_ch is not None else dist[b-1,e],ye=yawerr[first_ch,e] if first_ch is not None else yawerr[b-1,e]))
print('gaps',len(out),'median/p90',np.median([x['gap'] for x in out]),np.percentile([x['gap'] for x in out],90))
print('first client-hit rel hit median/p90/nochit',np.median([x['first_ch'] for x in out if x['first_ch']>=0]),np.percentile([x['first_ch'] for x in out if x['first_ch']>=0],90),sum(x['first_ch']<0 for x in out)/len(out))
print('miss swings before first hit mean/p90',np.mean([x['miss_swings'] for x in out]),np.percentile([x['miss_swings'] for x in out],90))
print('firstch dist median/p90 yaw median/p90',np.median([x['dist'] for x in out]),np.percentile([x['dist'] for x in out],90),np.median([x['ye'] for x in out]),np.percentile([x['ye'] for x in out],90))
print('by gap <=11,12-20,>20')
for lo,hi in [(0,11),(12,20),(21,999)]:
 q=[x for x in out if lo<=x['gap']<=hi]
 if q:print(lo,hi,len(q),'firstchmed',np.median([x['first_ch'] for x in q if x['first_ch']>=0]),'missmean',round(np.mean([x['miss_swings'] for x in q]),2),'distmed',round(np.median([x['dist'] for x in q]),2),'yemed',round(np.median([x['ye'] for x in q]),1))

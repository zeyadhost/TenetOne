#!/usr/bin/env python3
"""Measure a checkpoint's forward and strafe speed around its own landed hits."""
import sys,copy,numpy as np,torch,yaml
sys.path.insert(0,'/home/ubuntu/repos/mc-pvp-ai/scripts');sys.path.insert(0,'/home/ubuntu/repos/mc-pvp-ai')
from match import load,STAGES
from mcpvp.rl.train import make_env
from mcpvp.rl.env import ACTION_DIMS,bot_actions
path=sys.argv[1];kind=sys.argv[2] if len(sys.argv)>2 else 'rusher'
dev='cuda';net,ck=load(path,dev);cfg=ck['cfg'];cfg['stages']=yaml.safe_load(open(STAGES))['stages']
st=copy.deepcopy(next(s for s in cfg['stages'] if s['name']=='boxing'));st['rules'].update(hits_to_win=100,max_ticks=1200)
N=256;T=600;env=make_env(cfg,st,N,557);rng=np.random.default_rng(1)
@torch.no_grad()
def choose(o):return net.act(torch.from_numpy(o).to(dev))[0].cpu().numpy()
pos=np.zeros((T,N,3));yaw=np.zeros((T,N));hits=np.zeros((T,N),bool);sprint=np.zeros((T,N),bool);fwdkey=np.zeros((T,N),bool);sprkey=np.zeros((T,N),bool)
for t in range(T):
 o=env.obs();act=np.zeros((N,2,len(ACTION_DIMS)),np.int64);act[:,0]=choose(o[:,0]);act[:,1]=bot_actions(kind,env,1,rng)
 _,_,info=env.step(act);pos[t]=env.sim.pos[:,0];yaw[t]=env.sim.yaw[:,0];hits[t]=info['hit'][:,0];sprint[t]=env.sim.sprint[:,0];fwdkey[t]=act[:,0,0]==2;sprkey[t]=act[:,0,3]==1
for off in range(-5,13):
 vals=[]; right=[]; spr=[]; fwdk=[]; sprk=[]
 for t in range(max(0,-off+1),min(T,T-off-1)):
  m=hits[t]
  if not m.any():continue
  a,b=t+off,t+off+1
  d=pos[b,m]-pos[a,m]
  yr=np.radians(yaw[a,m]);sy=np.sin(yr);cy=np.cos(yr)
  vals.append((d[:,0]*(-sy)+d[:,2]*cy)*20)
  right.append((d[:,0]*(-cy)-d[:,2]*sy)*20)
  spr.append(sprint[a,m]);fwdk.append(fwdkey[a,m]);sprk.append(sprkey[a,m])
 vals=np.concatenate(vals) if vals else np.array([])
 rightv=np.concatenate(right) if right else np.array([])
 spr=np.concatenate(spr) if spr else np.array([]);fwdk=np.concatenate(fwdk) if fwdk else np.array([]);sprk=np.concatenate(sprk) if sprk else np.array([])
 print(off,round(vals.mean(),3),round(np.median(vals),3),round(np.median(rightv),3),round(np.abs(rightv).mean(),3),round(spr.mean(),2),round(fwdk.mean(),2),round(sprk.mean(),2),len(vals))

import json,struct,math,collections,numpy as np
F='/home/ubuntu/data/human/CKingsley-20261215-163556.jsonl'
rows=[json.loads(l) for l in open(F)][1:]
hp=None; hyaw=0; bp=None; byaw=0
ev=[]  # (t, who_hit) H or B, with geometry
swings=[]; atk=[]
marks=[]
def sb(b): return b-256 if b>127 else b
for r in rows:
    if 'mark' in r: marks.append(r); continue
    t,d,i,p=r['t'],r['d'],r['id'],bytes.fromhex(r['p'])
    if d=='c':
        if i in(4,6): hp=struct.unpack('>ddd',p[:24])
        if i==6: hyaw=struct.unpack('>f',p[24:28])[0]
        if i==5: hyaw=struct.unpack('>f',p[:4])[0]
        if i==10: swings.append(t)
        if i==2: atk.append(t)
    else:
        if i==0x0C: 
            x,y,z=struct.unpack('>iii',p[17:29]); bp=[x/32,y/32,z/32]; byaw=p[29]*360/256
        elif i==0x18 and p[0]==0:
            x,y,z=struct.unpack('>iii',p[1:13]); bp=[x/32,y/32,z/32]; byaw=p[13]*360/256
        elif i in(0x15,0x17) and p[0]==0 and bp:
            bp=[bp[0]+sb(p[1])/32,bp[1]+sb(p[2])/32,bp[2]+sb(p[3])/32]
            if i==0x17: byaw=p[4]*360/256
        elif i==0x16 and p[0]==0: byaw=p[1]*360/256
        elif i==0x1A and p[4]==2 and hp and bp:
            who='H' if p[:4]==b'\0\0\0\0' else 'B'
            dx,dz=hp[0]-bp[0],hp[2]-bp[2]; dist=math.hypot(dx,dz)
            # angle of human off the bot's facing, and bot off the human's facing
            tb=math.degrees(math.atan2(-dx,dz)); offb=(tb-byaw+180)%360-180
            th=math.degrees(math.atan2(dx,-dz)); offh=(th-hyaw+180)%360-180
            ev.append((t,who,dist,offb,offh))
print('marks',[(m['mark'],round(m['t'])) for m in marks])
sw=np.array(swings); iv=np.diff(sw); act=iv[iv<0.5]
print('human swings',len(sw),'cps in bursts',round(1/act.mean(),1),'median interval',round(np.median(act),3),'p10/p90',np.round(np.percentile(act,[10,90]),3),'cv',round(act.std()/act.mean(),2))
# cps in 1s windows
w=np.histogram(sw,bins=np.arange(0,sw.max()+1,1))[0]; print('per-second cps: median active',np.median(w[w>0]),'p90',np.percentile(w[w>0],90),'max',w.max())
print('attack packets',len(atk),'landed',sum(1 for e in ev if e[1]=='H'),'bot landed',sum(1 for e in ev if e[1]=='B'))
print('marks',[(m['mark'],round(m['t'],1),m.get('hits')) for m in marks])
sw=np.array(swings)
# label each bot hit: human swings in the previous 1.5s
seq=[];
for e in ev:
    hs=((sw>e[0]-1.5)&(sw<=e[0])).sum()
    seq.append((round(e[0],2),e[1],round(e[2],2),round(e[3]),hs))
# bot runs with passive human
runs=[];cur=[]
for s in seq:
    if s[1]=='B': cur.append(s)
    else:
        if cur: runs.append(cur); cur=[]
if cur: runs.append(cur)
for r in runs:
    print(len(r),'t',r[0][0],'-',r[-1][0],'human swings around',[x[4] for x in r],'dist',[x[2] for x in r],'botaim',[x[3] for x in r])
print('human hits',sum(1 for e in ev if e[1]=='H'),'bot hits',sum(1 for e in ev if e[1]=='B'))
bt=np.array([e[0] for e in ev if e[1]=='B' and e[0]>45]); g=np.diff(bt)
print('passive gaps s: median',np.median(g),'p25/75',np.percentile(g,[25,75]),'hits/s',len(bt)/(bt[-1]-bt[0]))

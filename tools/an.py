import json,struct,math,collections,numpy as np
F='/home/ubuntu/data/human/CKingsley-20261215-162110.jsonl'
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
def runs(seq):
    out=collections.defaultdict(list); cur=None;n=0
    for w in seq:
        if w==cur:n+=1
        else:
            if cur:out[cur].append(n)
            cur,n=w,1
    out[cur].append(n); return out
R=runs([e[1] for e in ev])
for k in 'HB':
    a=np.array(R[k]); print(k,'runs',len(a),'mean',round(a.mean(),2),'max',a.max(),'share of hits in 3+',round(a[a>=3].sum()/a.sum(),2),'dist',np.bincount(a)[1:12])
E=np.array([(e[0],e[2],e[3],e[4]) for e in ev]); who=np.array([e[1] for e in ev])
for k in 'HB':
    m=who==k; print(k,'hit dist median',round(np.median(E[m,1]),2),'bot aim off human: median',round(np.median(np.abs(E[m,2])),1),'p90',round(np.percentile(np.abs(E[m,2]),90),1),'| human aim off bot median',round(np.median(np.abs(E[m,3])),1))
# during human combos (run index>=3) how far off is the bot's facing
idx=0; off_in=[];off_first=[]
seq=[e[1] for e in ev]; n=0
for j,e in enumerate(ev):
    n = n+1 if j and seq[j-1]==e[1] else 1
    if e[1]=='H': (off_in if n>=3 else off_first).append(abs(e[3]))
print('bot aim error when hit: first two hits median',round(np.median(off_first),1),' deep in combo (3+) median',round(np.median(off_in),1),'p90',round(np.percentile(off_in,90),1), len(off_in))
# by third of round
for m0,m1 in [(marks[i]['t'],marks[i+1]['t']) for i in range(0,6,2)]:
    for a,b in [(0,1/3),(1/3,2/3),(2/3,1)]:
        lo,hi=m0+a*(m1-m0),m0+b*(m1-m0); s=[e for e in ev if lo<=e[0]<hi]
        print(' ',sum(1 for e in s if e[1]=='H'),sum(1 for e in s if e[1]=='B'),end=' |')
    print()
# continuous tracking: human aim error each client tick within 3.5 blocks
hp=None;hyaw=0;bp=None;errs=[];turn=[];last=None
for r in rows:
    if 'mark' in r: continue
    t,d,i,p=r['t'],r['d'],r['id'],bytes.fromhex(r['p'])
    if d=='s':
        if i==0x0C: x,y,z=struct.unpack('>iii',p[17:29]); bp=[x/32,y/32,z/32]
        elif i==0x18 and p[0]==0: x,y,z=struct.unpack('>iii',p[1:13]); bp=[x/32,y/32,z/32]
        elif i in(0x15,0x17) and p[0]==0 and bp: bp=[bp[0]+sb(p[1])/32,bp[1]+sb(p[2])/32,bp[2]+sb(p[3])/32]
    elif i in (4,5,6):
        if i in(4,6): hp=struct.unpack('>ddd',p[:24])
        if i==6: hyaw=struct.unpack('>f',p[24:28])[0]
        if i==5: hyaw=struct.unpack('>f',p[:4])[0]
        if hp and bp:
            dx,dz=bp[0]-hp[0],bp[2]-hp[2]; dist=math.hypot(dx,dz)
            if 0.5<dist<3.5:
                errs.append(abs((math.degrees(math.atan2(-dx,dz))-hyaw+180)%360-180))
                if last is not None: turn.append(abs((hyaw-last+180)%360-180))
        last=hyaw
e=np.array(errs);tu=np.array(turn)
print('HUMAN tracking error within 3.5 blocks: median',round(np.median(e),1),'p75',round(np.percentile(e,75),1),'p90',round(np.percentile(e,90),1),'share<10deg',round((e<10).mean(),2),'n',len(e))
print('HUMAN turn deg/tick: median',round(np.median(tu),1),'p90',round(np.percentile(tu,90),1),'p99',round(np.percentile(tu,99),1))
# drift: bot distance from round-start spot at each hit, vs who lands
print('--- drift')
starts=[m['t'] for m in marks if m['mark']=='round_start'][:3]; ends=[m['t'] for m in marks if m['mark']=='round_end'][:3]
bp=None; track=[]
for r in rows:
    if 'mark' in r or r['d']!='s': continue
    i,p=r['id'],bytes.fromhex(r['p'])
    if i==0x0C: x,y,z=struct.unpack('>iii',p[17:29]); bp=[x/32,y/32,z/32]
    elif i==0x18 and p[0]==0: x,y,z=struct.unpack('>iii',p[1:13]); bp=[x/32,y/32,z/32]
    elif i in(0x15,0x17) and p[0]==0 and bp: bp=[bp[0]+sb(p[1])/32,bp[1]+sb(p[2])/32,bp[2]+sb(p[3])/32]
    if bp: track.append((r['t'],bp[0],bp[2]))
T=np.array(track)
for s,e in zip(starts,ends):
    m=(T[:,0]>=s+0.5)&(T[:,0]<=e); seg=T[m]; o=seg[0,1:]
    d=np.hypot(seg[:,1]-o[0],seg[:,2]-o[1])
    qs=[d[int(len(d)*q)-1] for q in (0.33,0.66,1.0)]
    print('round start',np.round(o,1),'dist from start at 1/3,2/3,end',np.round(qs,1),'abs end',np.round(seg[-1,1:],1))

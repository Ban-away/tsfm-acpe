"""Lock contemporaneous controls without selecting on temperatures."""
import json,sys,math,csv
from collections import defaultdict,Counter
from pathlib import Path
from datetime import datetime
from itertools import combinations
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

assert __debug__
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'Maintenance02'))
from pair import read, seal, dump, choose, disjoint
windows=((-22,-16),(-14,-8),(-7,-1),(1,7))
def stamp(t):
    return datetime.fromisoformat(t)
def date(t):
    return stamp(t).toordinal()

def lock(root, path):
    sel=json.loads(path.read_bytes())
    assert seal(sel)=='317b7fe83926c77bccde8cb074d958e217d6a18d9bd25d0ed53b0951a48e0ff2'
    assert len(sel)==29 and sum(len(u['times']) for u in sel)==99
    ids={}; dayrows=defaultdict(list); dual=defaultdict(dict); recs={}
    fields='installation_id physical_engine_id aircraft_id engine_position observation_datetime observation_index days_since_install ZPCN12'
    for i,e,a,pos,t,ix,days,speed in read(root,'observations.csv',fields):
        assert ids.setdefault(i,(a,e,pos))==(a,e,pos)
        assert pos in ('1','2') and float(days)>=0 and float(speed)>0
        assert pos not in dual[a,t]
        dual[a,t][pos]=i
        recs[i,t]=float(speed)
        dayrows[i].append((t,int(ix),float(days)))
    assert len(recs)==33459
    first=min(date(t) for i,t in recs)
    for i in dayrows:dayrows[i].sort()
    times=defaultdict(list)
    for (a,t),v in sorted(dual.items()):
        if len(v)==2:times[v['1'],v['2']].append(t)
    assert sum(map(len,times.values()))==16063
    def key(ins):
        u,v=(ids[i] for i in ins)
        assert (u[2],v[2])==('1','2') and u[0]==v[0] and u[1]!=v[1]
        return (u[0],u[1],v[1])
    washes=[]
    for i,e,d in read(root,'wash_events.csv','installation_id physical_engine_id wash_datetime'):
        assert ids[i][1]==e
        washes.append((date(d),(ids[i][0],e)))
    assert len(washes)==412
    used={(i,t) for x in sel for i in x['ins'] for ss in x['times'] for t in ss}
    assert len(used)==792
    def exposure(ins,day,quads):
        age=[]; nh=[]; seq=[]
        for i in ins:
            history=[r for r in dayrows[i] if date(r[0])<day]
            t,idx,days=history[-1]
            age.append(days+(day-date(t)))
            nh.append(len(history))
            seq.append(idx)
        daily=[date(t)-day for t in times[tuple(ins)]]
        pre=sum(-22<=a<0 for a in daily)
        gap=min(o for o in daily if o>0)-max(o for o in daily if o<0)
        yy=np.array([[[recs[i,t] for i in ins] for t in seq4] for seq4 in quads])
        tm=np.array([[date(t)-day for t in seq4] for seq4 in quads])
        return dict(age=age,n=nh,idx=seq,pre=pre,gap=gap,phase=np.median(yy,axis=0).tolist(),
                    speed=np.median(yy.reshape(-1,2),axis=0).tolist(),days=np.median(tm,axis=0).tolist())
    def diff(a,b):
        x,y=np.array(a),np.array(b)
        return 2*abs(x-y)/(x+y)
    def cost(a,b):
        def lr(field,k):
            return float(np.square(np.log((np.array(a[field])+k)/(np.array(b[field])+k))).mean())
        return float(np.square(diff(a['phase'],b['phase'])/.01).mean()+lr('age',30)+lr('n',1)
                     +lr('pre',0)+np.square((np.array(a['days'])-b['days'])/7).mean())
    candidates=[]; screened=Counter(); info=[]; reach=defaultdict(set)
    for j,x in enumerate(sel):
        day=x['day']
        assert list(key(x['ins']))==x['key']
        z=exposure(x['ins'],day,x['times'])
        info.append(z)
        for ins,clock in sorted(times.items()):
            m=key(ins)
            if not disjoint(m,x['key']):continue
            if not all(any(l<=date(t)-day<=h for t in clock) for l,h in windows):continue
            reach['observed_all'].add(j)
            if any(day-22<=w<=day+7 and not disjoint(m,q) for w,q in washes):continue
            reach['no_record'].add(j)
            blocks=[[((t,recs[ins[0],t],recs[ins[1],t]),) for t in clock if lo<=date(t)-day<=hi
                     and all((i,t) not in used for i in ins)] for lo,hi in windows]
            if min(map(len,blocks))<3:continue
            reach['three_per_period'].add(j)
            a,b,c,d=blocks
            matches=choose(choose(a,b),choose(c,d))
            if len(matches)<3:continue
            reach['within'].add(j)
            quads=[[v[0] for v in ss] for ss in matches]
            meta=exposure(ins,day,quads)
            if max(diff(z['speed'],meta['speed']))>.01:continue
            reach['speed'].add(j)
            if not .5<=z['pre']/meta['pre']<=2:continue
            reach['pre_count'].add(j)
            candidates.append(dict(k=j,key=m,ins=ins,day=day,times=quads,meta=meta,cost=cost(z,meta)))
    n=len(candidates)
    selected=[]
    if n:
        constraints=[]
        for ia,ib in combinations(range(n),2):
            a,b=candidates[ia],candidates[ib]
            if a['k']==b['k'] or (abs(a['day']-b['day'])<=29 and not disjoint(a['key'],b['key'])):
                row=np.zeros(n);row[[ia,ib]]=1
                constraints.append(LinearConstraint(row,ub=1))
        def solve(c,cc):
            v=milp(c,integrality=np.ones(n),bounds=Bounds(0,1),constraints=cc,options=dict(mip_rel_gap=0.0))
            assert v.success and max(abs(v.x-np.round(v.x)))<1e-6
            return [candidates[i] for i in np.flatnonzero(v.x>.5)]
        count=len(solve(-np.ones(n),constraints))
        selected=solve([x['cost'] for x in candidates],constraints+[LinearConstraint(np.ones(n),count,count)])
    assert len({q['k'] for q in selected})==len(selected)
    for q in selected:
        for pair in q['times']:
            for i in q['ins']:
                for t in pair:
                    assert (i,t) not in used
                    used.add((i,t))
    packed=dict(original=sel,controls=selected,info=info,first=first)
    report=dict(sha256=seal(packed),reached={k:len(reach[k]) for k in
        ('observed_all','no_record','three_per_period','within','speed','pre_count')},
        edges=n,selected=len(selected),control_quadruples=sum(len(c['times']) for c in selected),
        control_aircraft=len(set(c['key'][0] for c in selected)),index_count_mismatch=sum(
            v['idx']!=v['n'] for v in info+[c['meta'] for c in selected]))
    print(report)
    return packed,report

if __name__=='__main__':
    obj,report=lock(Path(sys.argv[1]),Path(sys.argv[2]))
    dump(Path(sys.argv[3]),obj)
    dump(here/'locked.json',report)

"""Select four-period sets using identifiers, dates and speed only. No model or temperature."""
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime
from itertools import combinations
import csv, json, hashlib, sys, math
import numpy as np
from scipy.optimize import linear_sum_assignment

assert __debug__
here = Path(__file__).resolve().parent
manifest = here.parent/'ExternalEligibility01'/'inputs.csv'

def sha(data):
    return hashlib.sha256(data).hexdigest()

def read(root, name, fields):
    f=root/name
    checks={Path(r['path']).name:r['sha256'] for r in csv.DictReader(manifest.open(encoding='utf8'))}
    assert name in ('observations.csv','wash_events.csv') and sha(f.read_bytes())==checks[name]
    with f.open(encoding='utf-8-sig',newline='') as fh:
        r=csv.reader(fh)
        h=next(r)
        ix=[h.index(field) for field in fields.split()]
        for row in r:
            yield tuple(row[j] for j in ix)

def dump(f, data):
    f.write_bytes((json.dumps(data,sort_keys=True,indent=2)+'\n').encode())

def seal(data):
    return sha(json.dumps(data,sort_keys=True,separators=(',',':')).encode())

def choose(a,b):
    # Each row is a tuple of one or two simultaneous dual-engine observations.
    if not a or not b:return []
    x=np.array([[v for r in z for v in r[1:]] for z in a],dtype=float)
    y=np.array([[v for r in z for v in r[1:]] for z in b],dtype=float)
    rel=2*abs(x[:,None,:]-y)/(x[:,None,:]+y)
    valid=(rel<=.01).all(axis=2)
    cost=(rel**2).sum(axis=2)
    penalty=1+min(len(a),len(b))*x.shape[1]*.01**2
    left,right=linear_sum_assignment(np.where(valid,cost,penalty))
    return [a[i]+b[j] for i,j in zip(left,right) if valid[i,j]]

def disjoint(a,b):
    return not (a[0]==b[0] or set(a[1:])&set(b[1:]))

def pack(root,out):
    installs={}
    obs=defaultdict(dict)
    for i,e,a,pos,t,v in read(root,'observations.csv',
        'installation_id physical_engine_id aircraft_id engine_position observation_datetime ZPCN12'):
        assert installs.setdefault(i,(a,e,pos))==(a,e,pos)
        assert i not in obs[t] and math.isfinite(float(v)) and float(v)>0
        obs[t][i]=float(v)
    assert len(installs)==48 and sum(map(len,obs.values()))==33459
    washes=defaultdict(list)
    for i,e,d in read(root,'wash_events.csv','installation_id physical_engine_id wash_datetime'):
        a,f,_=installs[i]
        assert e==f and datetime.fromisoformat(d).time()==datetime.min.time()
        washes[datetime.fromisoformat(d).toordinal(),a].append(i)
    episodes=[]
    for (day,a),ins in sorted(washes.items()):
        ins=tuple(sorted(ins,key=lambda x:(installs[x][2],x)))
        key=(a,)+tuple(installs[x][1] for x in ins)
        assert 1<=len(ins)<=2 and len(set(key[1:]))==len(set(installs[x][2] for x in ins))==len(ins)
        episodes.append((day,ins,key))
    dual=[u for u in episodes if len(u[1])==2]
    single=[u for u in episodes if len(u[1])==1]
    assert len(single)==28 and len(dual)==192
    linked=defaultdict(list)
    for t,rows in sorted(obs.items()):
        day=datetime.fromisoformat(t).toordinal()
        for i,j in combinations(sorted(rows,key=lambda x:(installs[x][2],x)),2):
            if installs[i][0]!=installs[j][0]:continue
            linked[i,j].append((day,(t,rows[i],rows[j])))
    assert sum(map(len,linked.values()))==16063
    cuts=Counter()
    selected=[]
    taken=set()
    for day,ins,key in dual:
        lo,hi=day-22,day+7
        if any(not disjoint(key,k) and lo<=d<=hi and (day,ins)!=(d,s)
               for d,s,k in episodes):
            cuts['additional_wash']+=1
            continue
        # In a single-side event the unwashed engine can be the other engine on that aircraft.
        # The aircraft identity covers both, and selected timestamps are checked separately.
        if any(not disjoint(key,k) and lo<=d+7 and hi>=d-7 for d,s,k in single):
            cuts['single_period_intersection']+=1
            continue
        if any(not disjoint(key,x['key']) and lo<=x['day']+7 and hi>=x['day']-22 for x in selected):
            cuts['overlap']+=1
            continue
        periods=[[(r,) for d,r in linked[ins] if start<=d-day<=end]
                 for start,end in [(-22,-16),(-14,-8),(-7,-1),(1,7)]]
        if min(map(len,periods))<3:
            cuts['insufficient_simultaneous']+=1
            continue
        a,b,c,d=periods
        sham=choose(a,b)
        real=choose(c,d)
        if min(len(sham),len(real))<3:
            cuts['within_pair_speed']+=1
            continue
        sets=choose(sham,real)
        if len(sets)<3:
            cuts['between_pair_speed']+=1
            continue
        for series in sets:
            for t,*_ in series:
                for e in key[1:]:
                    assert (e,t) not in taken
                    taken.add((e,t))
        selected.append(dict(day=day,key=key,ins=ins,times=[[r[0] for r in s] for s in sets]))
    assert sum(cuts.values())+len(selected)==192
    assert 8*sum(len(x['times']) for x in selected)==len(taken)
    for x,y in combinations(selected,2):
        assert disjoint(x['key'],y['key']) or abs(x['day']-y['day'])>=30
    summary={'dual':len(dual),'excluded_in_order':dict(cuts),'retained':len(selected),
             'aircraft':len(set(x['key'][0] for x in selected)),
             'engines':len(set(e for x in selected for e in x['key'][1:])),
             'quadruples':len(taken)//8,'readings':len(taken),'key_sha256':seal(selected)}
    dump(out,selected)
    dump(here/'paired.json',summary)
    print(summary)

if __name__=='__main__':
    pack(Path(sys.argv[1]),Path(sys.argv[2]))

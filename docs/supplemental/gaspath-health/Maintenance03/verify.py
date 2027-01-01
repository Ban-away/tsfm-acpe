"""Independent raw-file checks, pairing and exhaustive capacity bounds, no model files."""
from pathlib import Path
from itertools import combinations
from collections import defaultdict
from datetime import datetime
from statistics import median
import hashlib,json,sys,csv
from math import isclose

assert __debug__
d=Path(__file__).resolve().parent
root=Path(sys.argv[1])
plan=json.loads(Path(sys.argv[2]).read_bytes())
assert hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).hexdigest()==json.loads((d/'locked.json').read_bytes())['sha256']
rep=json.loads((d/'audit.json').read_bytes())
orig=plan['original']
ctrl=plan['controls']
events={}
values={}
inst={}
clocks=defaultdict(set)
def read(name,fields):
    with (root/name).open(encoding='utf-8-sig',newline='') as f:
        raw=csv.reader(f)
        cols=next(raw)
        ix=[cols.index(s) for s in fields.split()]
        for row in raw:yield tuple(row[i] for i in ix)
def day(t):
    return datetime.strptime(t[:10],'%Y-%m-%d').toordinal()
for i,e,a,z,t,y,v in read('observations.csv','installation_id physical_engine_id aircraft_id engine_position observation_datetime ZT49 ZPCN12'):
    assert inst.setdefault(i,(a,e,z))==(a,e,z)
    assert (i,t) not in values
    values[i,t]=float(y),float(v)
    clocks[i].add(t)
for i,t in read('wash_events.csv','installation_id wash_datetime'):
    events[i,day(t)]=inst[i][:2]
assert len(events)==412 and len(values)==33459
def ratio(r,s):return abs(r-s)/((r+s)/2)
used=set()
def statistics(obj,wash):
    left,right=obj['ins']
    a,e,pos=inst[left]
    b,f,rpos=inst[right]
    assert a==b and e!=f and [a,e,f]==obj['key'] and (pos,rpos)==('1','2')
    day0=obj['day']
    target={(i,day0) for i in (left,right)} if wash else set()
    assert {(i,day1) for (i,day1),(air,engine) in events.items() if day0-22<=day1<=day0+7 and
           (air==a or engine in (e,f))}==target
    where=clocks[left]&clocks[right]
    exposure=sum(day0-22<=day(t)<day0 for t in where)
    effect=[];speed=[]
    assert len(obj['times'])>=3
    for i in (left,right):
        deltas=[];obs=[]
        for seq in obj['times']:
            for tt,lo in zip(seq,[-22,-14,-7,1],strict=True):
                assert 0<=day(tt)-day0-lo<=6
                assert (inst[i][1],tt) not in used
                used.add((inst[i][1],tt))
            A,B,C,D=[values[i,t][0] for t in seq]
            deltas.append((D+A)-(C+B))
            vals=[values[i,t][1] for t in seq]
            for j,k in [(0,1),(2,3),(0,2),(1,3)]:assert ratio(vals[j],vals[k])<=.01
            obs.extend(vals)
        effect.append(median(deltas));speed.append(median(obs))
    return effect,speed,exposure
orig_data=[statistics(u,True) for u in orig]
before=[max(v[0]) for v in orig_data]
assert before==rep['event_S']
pairs=[];after=[];common=[];same=total=0
for i,c in enumerate(ctrl):
    j=c['k'];o=orig[j];pairs.append([o,c])
    assert not set(o['key'])&set(c['key']) and o['day']==c['day']
    signed,v,n=statistics(c,False)
    assert max(map(ratio,orig_data[j][1],v))<=.01 and .5<=orig_data[j][2]/n<=2
    common.append((signed[0]+signed[1])/2)
    effect=max(y-common[-1] for y in orig_data[j][0])
    assert effect==rep['control']['details'][i]['net']
    after.append(effect)
    for k in range(4):
        days={day(ss[k]) for ss in c['times']}
        for ss in o['times']:
            same+=day(ss[k]) in days
            total+=1
assert (same,total)==(rep['control']['calendar']['same_day'],rep['control']['calendar']['n_compared'])
for u,v in combinations(ctrl,2):
    if set(u['key'])&set(v['key']):assert abs(u['day']-v['day'])>29
assert median(after)==rep['control']['after']['median'] and len(used)==1168

def enumerate_disjoint(rows,x,target):
    n=len(x);adj=[set() for _ in rows]
    for i,j in combinations(range(n),2):
        if set(rows[i][0])&set(rows[j][0]) or abs(rows[i][1]-rows[j][1])<30:
            adj[i].add(j);adj[j].add(i)
    groups=[]; seen=set()
    for k in range(n):
        if k in seen:continue
        stack=[k];current=set()
        while stack:
            q=stack.pop()
            if q not in current:current.add(q);stack.extend(adj[q]-current)
        groups.append(sorted(current));seen.update(current)
    assert [len(z) for z in groups]==target['sizes']
    assert [median(x[i] for i in z) for z in groups]==target['by_group']
    # Exhaust all independent subsets by include / exclude, not by maximal clique search.
    best=-1;examples=[]
    def rec(ix,pool):
        nonlocal best,examples
        if len(ix)+len(pool)<best:return
        if not pool:
            if len(ix)>best:best=len(ix);examples=[]
            if len(ix)==best:examples.append(ix)
            return
        k=pool[0]
        rec(ix+[k],[j for j in pool[1:] if j not in adj[k]])
        rec(ix,pool[1:])
    rec([],list(range(n)))
    q=target['maximum_disjoint']
    assert (best,len(examples))==(q['n'],q['n_sets'])
    for key,fn in [('neg_range',lambda vs:sum(v<0 for v in vs)),('median_range',median)]:
        vals=[fn([x[i] for i in s]) for s in examples]
        assert [min(vals),median(vals),max(vals)]==q[key]
    return len(groups),best,len(examples)
check1=enumerate_disjoint([(e['key'],e['day']) for e in orig],before,rep['by_object_time'])
check2=enumerate_disjoint([(o['key']+c['key'],o['day']) for o,c in pairs],after,rep['control']['by_object_time'])
print('Verified groups, maximum disjoint, number of maxima',check1,check2)
print('Engine observations and days',len(used),same,total)
print('Treated, comparator, any aircraft',*[len(set(e['key'][0] for e in g)) for g in
      ([o for o,c in pairs],ctrl,[e for p in pairs for e in p])])

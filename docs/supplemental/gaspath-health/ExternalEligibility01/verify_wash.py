"""Independent pairing check using the original timestamp keys and exhaustive subset DP.
Run after wash.py. Only event IDs, dates, shaft speed and measured temperature are parsed.
"""
import csv,math,json,sys,statistics
from pathlib import Path
from datetime import datetime
from collections import defaultdict,Counter
from functools import lru_cache

assert __debug__
p=Path(sys.argv[1])
m=statistics.median
def read(name):
    with (p/name).open(encoding='utf-8-sig',newline='') as s:
        yield from csv.reader(s)
d=read('observations.csv')
h=next(d)
idx=[h.index(k) for k in ['installation_id','physical_engine_id','aircraft_id',
    'engine_position','observation_datetime','ZPCN12','ZT49']]
twins=defaultdict(dict); reg={}
for row in d:
    i,e,a,b,t,v,y=[row[q] for q in idx]
    t=datetime.fromisoformat(t)
    assert reg.setdefault(i,(a,e,b))==(a,e,b) and i not in twins[a,t]
    twins[a,t][i]=(float(v),float(y))
assert all(len(x)<=2 for x in twins.values())
dates=defaultdict(list)
r=read('wash_events.csv')
next(r)
for i,e,t,_ in r:
    a,c,b=reg[i]
    assert c==e
    dates[a,datetime.fromisoformat(t).date()].append(i)
daily=defaultdict(list)
for (a,t),rows in twins.items():
    if len(rows)==2:
        daily[a,t.date()].append((t,rows))
used=set();runs=[];candidates=Counter();roster=set()
for (a,w),ops in sorted(dates.items(),key=lambda x:(x[0][1],x[0][0])):
    if len(ops)!=1:continue
    if sum(len(v) for (ac,day),v in dates.items() if a==ac and abs((w-day).days)<=7)>1:
        continue
    i=ops[0]
    other=defaultdict(lambda:[[],[]])
    for (ac,day),vals in daily.items():
        if ac!=a or not 0<abs((day-w).days)<=7:continue
        for t,z in vals:
            if i not in z:continue
            j,=z.keys()-{i}
            if any((reg[k][1],t) in used for k in z):continue
            if not all(math.isfinite(v) and math.isfinite(y) and v>0 for v,y in z.values()):continue
            other[j][day>w].append((t,z[i][0],z[j][0],z[i][1]-z[j][1]))
    ok=[]
    for j,(L,H) in other.items():
        L.sort();H.sort()
        if min(len(L),len(H))<3:continue
        assert len(H)<20
        def solve():
            @lru_cache(None)
            def rec(n,bits):
                if n==len(L):return (0,0.,())
                opts=[rec(n+1,bits)]
                for k,z in enumerate(H):
                    if (1<<k)&bits:continue
                    ds=[abs(L[n][v]-z[v])/((L[n][v]+z[v])/2) for v in [1,2]]
                    if max(ds)>.01:continue
                    count,cost,pairs=rec(n+1,bits|(1<<k))
                    opts.append((count-1,cost+sum(x*x for x in ds),((n,k),)+pairs))
                return min(opts)
            return rec(0,0)
        n,cost,pairs=solve()
        if n<=-3:ok.append((j,[(L[x],H[y]) for x,y in pairs]))
    if len(ok)!=1:continue
    j,pairs=ok[0]
    keys={a,reg[i][1],reg[j][1]}
    assert not keys&roster
    roster.update(keys)
    for left,right in pairs:
        for k in (i,j):
            for obs in (left,right):
                key=reg[k][1],obs[0]
                assert key not in used
                used.add(key)
    runs.append((len(pairs),m(r[3]-l[3] for l,r in pairs)))
q=json.loads(Path(__file__).with_name('wash_summary.json').read_text())
effect=[v for n,v in runs]
assert len(runs)==q['n_components']==q['disposition']['accepted']
assert sum(n for n,v in runs)==q['n_pairs']
assert m(effect)==q['median'] and sum(v<0 for v in effect)==q['n_neg']
jack=[m(effect[:k]+effect[k+1:]) for k in range(len(runs))]
assert [min(jack),max(jack)]==q['delete_one_range']
print('Independent check passed. Pairs and changes, sorted by change:',sorted(runs,key=lambda s:s[1]))

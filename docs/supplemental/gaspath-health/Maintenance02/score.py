"""Run after locking paired.json. No output of installation IDs or event times."""
from math import comb,isfinite
from statistics import median as med
from itertools import combinations
import sys,json
from pathlib import Path
from pair import read, seal, dump, here

assert __debug__
root=Path(sys.argv[1])
sel=json.loads(Path(sys.argv[2]).read_bytes())
pre=json.loads((here/'paired.json').read_bytes())
assert seal(sel)==pre['key_sha256']=='317b7fe83926c77bccde8cb074d958e217d6a18d9bd25d0ed53b0951a48e0ff2'
allowed={(i,t) for v in sel for i in v['ins'] for series in v['times'] for t in series}
assert len(allowed)==pre['readings']==8*pre['quadruples']
vals={(i,t):float(s) for i,t,s in read(root,'observations.csv',
     'installation_id observation_datetime ZT49') if (i,t) in allowed}
assert set(vals)==allowed and all(map(isfinite,vals.values()))

def sign(x):
    return dict(negative=sum(t<0 for t in x),positive=sum(t>0 for t in x),
                zero=sum(t==0 for t in x))

def interval(xs):
    z=sorted(xs)
    n=len(z)
    # largest 1-indexed k for which 40*P(X<=k-1)<=1
    tail=0
    k=0
    for j in range(n):
        if 40*(tail+comb(n,j))>2**n:break
        k+=1
        tail+=comb(n,j)
    assert k>0
    return [z[k-1],z[n-k]],k,1-2*tail/2**n

groups=[]
events=[]
for event in sel:
    sides=[]
    for i in event['ins']:
        changes=[]
        for seq in event['times']:
            a,b,c,d=[vals[i,t] for t in seq]
            changes.append((b-a,d-c,(d-c)-(b-a)))
        sides.append([med(x) for x in zip(*changes)])
    score=max(row[2] for row in sides)
    events.append(dict(n=len(event['times']),by_side=sides,score=score))
    keys={('airframe',event['key'][0])}|{('engine',e) for e in event['key'][1:]}
    inds=[len(events)-1]
    for g in groups[:]:
        if keys&g[0]:
            keys.update(g[0])
            inds.extend(g[1])
            groups.remove(g)
    groups.append((keys,sorted(inds)))
assert all(not a[0]&b[0] for a,b in combinations(groups,2))
assert sorted(i for g in groups for i in g[1])==list(range(pre['retained']))
groups.sort(key=lambda g:g[1])
parts=[[events[i] for i in ids] for _,ids in groups]
stats=[med(e['score'] for e in g) for g in parts]
ev=[e['score'] for e in events]
n=len(stats)
result={'n_groups':n,'members':parts,'group_scores':stats,'event_signs':sign(ev),
        'group_signs':sign(stats),'primary_median':med(stats),
        'event_both_up':sum(min(v[2] for v in e['by_side'])>0 for e in events)}
if n>=10:
    ci,k,coverage=interval(stats)
    result.update(interval=ci,order=k,coverage=coverage,
                  direction='supports' if ci[1]<0 else 'opposes' if ci[0]>=0 else 'undetermined')
elif n>=2:
    j=[med(stats[:i]+stats[i+1:]) for i in range(n)]
    result.update(delete_one=[min(j),max(j)],direction='descriptive only')
print({k:v for k,v in result.items() if k!='members'})
dump(here/'outcome.json',result)

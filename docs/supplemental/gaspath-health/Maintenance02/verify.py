"""Verify the sealed selection and all temperature summaries via a second algorithm.
Only load the measurement fields named in protocol.md. Run with assertions enabled.
"""
import sys, csv, json, hashlib
from datetime import date
from itertools import combinations, product
from pathlib import Path
from collections import Counter,defaultdict
from statistics import median
import networkx as nx
from scipy.stats import binom

assert __debug__
base=Path(__file__).resolve().parent
root=Path(sys.argv[1])
plan=json.loads(Path(sys.argv[2]).read_bytes())
p=json.loads((base/'paired.json').read_bytes())
t=json.loads((base/'outcome.json').read_bytes())
assert hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).hexdigest()==p['key_sha256']
def rows(name,keys):
    with (root/name).open(encoding='utf-8-sig',newline='') as f:
        r=csv.reader(f)
        hdr=next(r)
        ids=[hdr.index(k) for k in keys.split()]
        for v in r:yield tuple(v[j] for j in ids)
def day(d):return date.fromisoformat(d[:10]).toordinal()
mapping={}
x={}
for i,e,a,s,tm,n,y in rows('observations.csv',
    'installation_id physical_engine_id aircraft_id engine_position observation_datetime ZPCN12 ZT49'):
    assert mapping.setdefault(i,(e,a,s))==(e,a,s)
    assert (i,tm) not in x
    x[i,tm]=float(n),float(y)
wash=defaultdict(list)
for i,tm in rows('wash_events.csv','installation_id wash_datetime'):
    wash[mapping[i][1],day(tm)].append(i)
assert len(x)==33459 and len(wash)==220
def prefix(k):
    a,d=k
    return a,[mapping[i][0] for i in wash[k]]
def conflict(k,h):
    a,es=prefix(k)
    b,fs=prefix(h)
    return a==b or bool(set(es)&set(fs))
prior={(e,day(tm)) for i,tm in x for e,a,_ in [mapping[i]]
       if any(len(wash[k])==1 and a==k[0] and abs(day(tm)-k[1])<=7 for k in wash)}
def match(left,right):
    edges=nx.Graph()
    for i,xx in enumerate(left):
        for j,yy in enumerate(right):
            dd=[abs(u-v)/(0.5*(u+v)) for s,r in zip(xx,yy)
                for u,v in zip(s[1:],r[1:])]
            if max(dd)<=.01:
                edges.add_edge(('a',i),('b',j),weight=-round(sum(k*k for k in dd)*10**18))
    sol=nx.max_weight_matching(edges,maxcardinality=True)
    return sorted(left[dict((u,v))['a']]+right[dict((u,v))['b']] for u,v in sol)

used=set()
accepted=[]
ties=[]
flips=[]
alternative=[]
scores=[]
diag=[]
excluded=Counter()
by_inst=defaultdict(set)
for i,tm in x:by_inst[i].add(tm)
for a,d in sorted((k for k in wash if len(wash[k])==2),key=lambda k:(k[1],k[0])):
    k=a,d
    if any(k!=h and conflict(k,h) and -22<=h[1]-d<=7 for h in wash):
        excluded['additional_wash']+=1
        continue
    if any(conflict(k,h) and -29<=h[1]-d<=14 and len(wash[h])==1 for h in wash):
        excluded['single_period_intersection']+=1
        continue
    if any(conflict(k,h) and abs(d-h[1])<=29 for h in accepted):
        excluded['overlap']+=1
        continue
    l,r=sorted(wash[k],key=lambda i:mapping[i][2])
    assert mapping[l][0]!=mapping[r][0] and mapping[l][2]!=mapping[r][2]
    times=sorted(by_inst[l]&by_inst[r])
    blocks=[[((tm,x[l,tm][0],x[r,tm][0]),) for tm in times if day(tm)-d in range(start,start+7)]
            for start in (-22,-14,-7,1)]
    if min(map(len,blocks))<3:
        excluded['insufficient_simultaneous']+=1
        continue
    left=match(*blocks[:2])
    right=match(*blocks[2:])
    if min(len(left),len(right))<3:
        excluded['within_pair_speed']+=1
        continue
    q=match(left,right)
    if len(q)<3:
        excluded['between_pair_speed']+=1
        continue
    j=len(accepted)
    assert (plan[j]['day'],plan[j]['ins'])==(d,[l,r])
    saved=sorted(plan[j]['times'])
    graph_keys=[[z[0] for z in quad] for quad in q]
    def velocity(series):
        return sorted(tuple((x[l,tm][0],x[r,tm][0]) for tm in z) for z in series)
    assert velocity(saved)==velocity(graph_keys)
    if saved!=graph_keys:flips.append(j)
    def event_score(series):
        return max(median(x[side,P][1]-x[side,N][1]+x[side,A][1]-x[side,B][1]
                          for A,B,N,P in series) for side in (l,r))
    alternative.append(event_score(graph_keys))
    # Exhaust every exchange of identical observed two-speed tuples within each period.
    # This keeps all four speed patterns fixed and changes only which timestamp represents them.
    variants=[]
    for b,block in enumerate(blocks):
        pool=defaultdict(list)
        for ((tm,s1,s2),) in block:
            pool[s1,s2].append(tm)
        options=[pool[x[l,z[b]][0],x[r,z[b]][0]] for z in saved]
        variants.append([v for v in product(*options) if len(set(v))==len(v)])
    outcomes=[event_score(list(zip(*alt))) for alt in product(*variants)]
    assert event_score(saved) in outcomes and alternative[-1] in outcomes
    ties.append((len(outcomes),min(outcomes),max(outcomes)))
    # Recalculate the precommitted statistic on the signed-off timestamps, never on the alternative.
    q=[[(tm,x[l,tm][0],x[r,tm][0]) for tm in z] for z in saved]
    accepted.append(k)
    sides=[]
    for i in (l,r):
        reps=[]
        for quad in q:
            for tm,*_ in quad:
                key=(mapping[i][0],tm)
                assert key not in used and (key[0],day(tm)) not in prior
                used.add(key)
            z=[x[i,v[0]][1] for v in quad]
            reps.append([z[1]-z[0],z[3]-z[2],z[0]+z[3]-z[1]-z[2]])
        sides.append([median(y) for y in zip(*reps)])
    scores.append(max(v[2] for v in sides))
    diag.append((max(v[0] for v in sides),max(v[1] for v in sides),scores[-1]))
assert excluded==p['excluded_in_order'] and len(accepted)==p['retained'] and len(used)==p['readings']
graph=nx.Graph()
graph.add_nodes_from(range(len(accepted)))
for i,j in combinations(graph.nodes,2):
    if conflict(accepted[i],accepted[j]):graph.add_edge(i,j)
groups=sorted(nx.connected_components(graph),key=min)
means=[median(scores[j] for j in g) for g in groups]
assert means==t['group_scores'] and median(means)==t['primary_median']
m=len(means)
assert m>=10
k=int(binom.ppf(.025,m,.5))
assert [sorted(means)[k-1],sorted(means)[m-k]]==t['interval']
assert abs(1-2*binom.cdf(k-1,m,.5)-t['coverage'])<1e-12
summary={'events_per_group':list(map(len,groups)),'distinct_wash_dates':len(set(d for _,d in accepted)),
         'overlapping_periods_across_groups':sum(abs(accepted[i][1]-accepted[j][1])<=29
            for i,j in combinations(graph.nodes,2) if not nx.has_path(graph,i,j)),
         'control_both_negative':sum(a<0 for a,b,c in diag),'wash_both_negative':sum(b<0 for a,b,c in diag),
         'adjusted_both_negative':sum(c<0 for a,b,c in diag),
         'raw_and_adjusted_negative':sum(b<0 and c<0 for a,b,c in diag)}
assert summary['adjusted_both_negative']==t['event_signs']['negative']
def summarize(seq):
    z=sorted(median(seq[j] for j in g) for g in groups)
    return dict(point=median(z),lower=z[k-1],upper=z[-k],negative_groups=sum(y<0 for y in z))
summary.update(graph_keys_changed=len(flips),graph_fit=summarize(alternative),
               events_with_speed_ties=sum(n>1 for n,_,_ in ties),
               events_with_score_range=sum(b!=c for _,b,c in ties),
               tie_counts=[n for n,_,_ in ties],tie_envelope=[
               summarize([u[side] for u in ties]) for side in [1,2]])
print('OK',summary)
(base/'checks.json').write_bytes((json.dumps(summary,indent=2)+'\n').encode())

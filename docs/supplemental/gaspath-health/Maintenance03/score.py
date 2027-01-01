"""Locked external diagnostic. No forecasts, inferred labels or company data."""
from match import read,here,seal,dump,date,Path,sys,json,combinations,math
from collections import Counter
from statistics import median as med
import networkx as nx

assert __debug__
def info(v):
    return dict(n=len(v),median=med(v),negative=sum(y<0 for y in v),zero=v.count(0))

def spread(v):
    return [min(v),med(v),max(v)]

def coverage(rows,score,calendar=True,allsets=True):
    # A node represents an entire event with its control, if present.
    gr=nx.Graph()
    gr.add_nodes_from(range(len(rows)))
    edges=Counter()
    for i,j in combinations(gr.nodes,2):
        overlap=abs(rows[i][0]-rows[j][0])<=29
        shared=bool(rows[i][1]&rows[j][1])
        edges['both' if shared and overlap else 'object' if shared else 'time' if overlap else 'none']+=1
        if shared or (calendar and overlap):gr.add_edge(i,j)
    groups=[sorted(g) for g in nx.connected_components(gr)]
    vals=[med(score[q] for q in group) for group in groups]
    result=dict(edges=dict(edges),sizes=list(map(len,groups)),by_group=vals,pooled=info(vals))
    if len(vals)>1:
        result['delete_one']=spread([med(vals[:j]+vals[j+1:]) for j in range(len(vals))])
    if allsets:
        c=list(nx.find_cliques(nx.complement(gr)))
        sz=max(map(len,c))
        largest=[g for g in c if len(g)==sz]
        result['maximum_disjoint']=dict(n=sz,n_sets=len(largest),
            median_range=spread([med([score[k] for k in g]) for g in largest]),
            neg_range=spread([sum(score[k]<0 for k in g) for g in largest]))
    if len(vals)>=10 and calendar:
        n=len(vals)
        k=max(j for j in range(1,n+1) if 40*sum(math.comb(n,l) for l in range(j))<=2**n)
        result['interval']=[sorted(vals)[k-1],sorted(vals)[-k]]
    return result

def units(v):
    return {('plane',v['key'][0])}|{('engine',e) for e in v['key'][1:]}

def main(root,packed):
    x=json.loads(packed.read_bytes())
    assert seal(x)==json.loads((here/'locked.json').read_bytes())['sha256']=='3ed4b6789a9f9fa384245f0152feb84c6fae06b5f2f24ba7550be1041885228a'
    original,controls,traits=x['original'],x['controls'],x['info']
    demand=[(i,t) for w in original+controls for i in w['ins'] for z in w['times'] for t in z]
    assert len(demand)==len(set(demand))==8*(99+47)
    demand=set(demand)
    y={(i,t):float(v) for i,t,v in read(root,'observations.csv',
        'installation_id observation_datetime ZT49') if (i,t) in demand}
    assert y.keys()==demand and all(math.isfinite(v) for v in y.values())
    def delta(w):
        return [med([y[i,d]-y[i,c]-y[i,b]+y[i,a] for a,b,c,d in w['times']]) for i in w['ins']]
    s=[max(delta(w)) for w in original]
    orig=[(w['day'],units(w)) for w in original]
    rep=dict(all_events=info(s),by_object=coverage(orig,s,False,False),
             by_object_time=coverage(orig,s))
    assert rep['by_object']['by_group']==json.loads((here.parent/'Maintenance02/outcome.json').read_bytes())['group_scores']
    blocks=[(w['day']-x['first'])//91 for w in original]
    dropped=[]
    for b in sorted(set(blocks)):
        ix=[j for j,q in enumerate(blocks) if q!=b]
        r=coverage([orig[j] for j in ix],[s[j] for j in ix],False,False)
        dropped.append(dict(removed=len(s)-len(ix),**r['pooled']))
    rep['calendar']=dict(nonempty=len(dropped),removed=dropped,
        delete_one_range=spread([q['median'] for q in dropped]))
    def exp(v,field):
        a=v[field]
        return med(a) if isinstance(a,list) else a
    rep['exposure']={}
    for col in ['age','n','pre','gap']:
        data=[exp(z,col) for z in traits]
        pivot=med(data)
        rep['exposure'][col]=dict(range=spread(data),
           low=info([v for z,v in zip(data,s) if z<=pivot]),
           high=info([v for z,v in zip(data,s) if z>pivot]))
    paired=[];base=[];adj=[];details=[];co=[];daily=[];centers=[]
    balance={k:[] for k in ['age','n','pre','gap','speed']}
    for c in controls:
        j=c['k']; o=original[j]
        assert o['day']==c['day'] and not units(c)&units(o)
        paired.append((o['day'],units(c)|units(o)))
        ctrl=delta(c); ref=med(ctrl)
        co.append(ref)
        base.append(s[j]);adj.append(s[j]-ref)
        details.append(dict(index=j+1,treated=delta(o),comparison=ctrl,base=s[j],net=adj[-1]))
        def days(q):
            return [[date(seq[i]) for seq in q['times']] for i in range(4)]
        for l,r in zip(days(o),days(c)):
            daily.extend(min(abs(d-u) for u in r) for d in l)
            centers.append(abs(med(l)-med(r)))
        for k in balance:
            za,zb=traits[j][k],c['meta'][k]
            if not isinstance(za,list):za,zb=[za],[zb]
            for u,v in zip(za,zb):
                balance[k].append((u,v,abs(u-v) if k!='speed' else 200*abs(u-v)/(u+v)))
    rep['control']=dict(before=info(base),after=info(adj),reference=info(co),details=details,
        paired_orig_quadruples=sum(len(original[c['k']]['times']) for c in controls),
        retained_negative=sum(u<0 and v<0 for u,v in zip(base,adj)),
        lost_negative=sum(u<0 and v>=0 for u,v in zip(base,adj)),
        gained_negative=sum(u>=0 and v<0 for u,v in zip(base,adj)),
        not_matched=info([s[j] for j in range(29) if j not in {c['k'] for c in controls}]),
        by_object=coverage(paired,adj,False),
        by_object_time=coverage(paired,adj), calendar=dict(n_compared=len(daily),
            same_day=daily.count(0),nearest_day=spread(daily),center_gap=spread(centers)),
        balance={k:dict(treated=med([q[0] for q in a]),comparator=med([q[1] for q in a]),
                      absolute_diff=spread([q[2] for q in a])) for k,a in balance.items()})
    rep['event_S']=s
    dump(here/'audit.json',rep)
    print('original',rep['by_object_time'])
    print('time blocks',len(dropped),rep['calendar']['delete_one_range'])
    print('exposures',rep['exposure'])
    print('controls',{k:v for k,v in rep['control'].items() if k!='details'})

if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))

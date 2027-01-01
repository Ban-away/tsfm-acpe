"""Read-only evidence audit. No label imputation, new forecast or threshold fit.
Run from the private project root with the original frozen archives.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from itertools import combinations

D=Path("reports/field_evidence02")
R=Path("runs/field_evidence02")
R.mkdir(exist_ok=True,mode=0o700)
A=Path('runs/s46_codex')
S=Path('runs/s55_codex')
U=np.load('runs/anchor01/starts.npz')
sealed=np.load(S/'sealed.npz')
key='parallel_pre'
b=sealed['bounds'][list(sealed['method']).index(key)]
flag=np.load('runs/field_events01/alerts.npz')['t']
period=pd.read_csv(R/'cue_check.csv')
cue=pd.to_datetime(period.time).to_numpy('datetime64[s]').astype('int64')
assert __debug__
assert len(np.unique(cue))==len(cue)==35 and (np.diff(flag)>0).all()
assert np.array_equal(np.bincount(U['p']),[8719,7859,17708,17652])
assert [len(set(U['g'][U['p']==q])) for q in range(4)]==[27,17,30,30]
fit,cal,g,alt=[set(U['g'][U['p']==q]) for q in range(4)]
assert g==alt and not (g & (fit|cal)) and not fit & cal
assert np.diff(np.sort(U['t'])).min()>=900
assert U['t'][U['p']==0].max()+800<=U['t'][U['p']==1].min()
assert U['t'][U['p']==1].max()+800<=U['t'][U['p']>=2].min()
ids=sorted(g,key=lambda j:U['t'][U['g']==j].min())
anon={x:i+1 for i,x in enumerate(ids)}
cache=[];stats=[];scope=[];groups=[];links=[];quality=[]
metrics=pd.read_csv("reports/s55_codex/metrics.csv")
def asdate(t):return pd.to_datetime(t,unit='s')
def counts(y,t):
    return np.searchsorted(y,t+800)-np.searchsorted(y,t+320)
def capacity(t):
    if not len(t):return 0
    # A full window must end before the outer 24h cutoff.
    return int((np.searchsorted(t,t+86400-800,'right')-np.arange(len(t))).max())
def graph_size(a,z):
    if min(len(a),len(z))<3:return 0
    mat=cKDTree(a).sparse_distance_matrix(cKDTree(z),1.0000000001,p=np.inf,output_type='coo_matrix')
    ix,j=mat.row,mat.col
    if len(ix)==0:return 0
    # Rounding tolerance only enlarges the graph. This graph is not a case list.
    ok=(abs(a[ix]-z[j])<=1.0+1e-11).all(1)
    h=csr_matrix((np.ones(ok.sum(),dtype=np.int8),(ix[ok],j[ok])),shape=mat.shape)
    return int((maximum_bipartite_matching(h,perm_type='column')>=0).sum())
def frame(tag,idx):
    f=np.load(S/(tag+'.npz'));c=np.load(A/(['episodes','offset'][idx]+'.npz'))
    j=f['phase']==2
    ix=f['i'][j]
    assert np.array_equal(ix,np.flatnonzero(c['p']==2))
    t=c['t'][ix];group=c['g'][ix];active=c['active'][ix]
    assert np.array_equal(active,f['active'][j]) and np.array_equal(group,f['g'][j])
    assert np.all(np.diff(t)>=1800)
    si=U['p']==idx+2
    support=U['support'][si]
    assert np.array_equal(U['t'][si],t) and np.array_equal(U['g'][si],group)
    power=c['x'][ix,:,0].astype(float)
    assert np.array_equal(active,np.ptp(power[:,312:],axis=1)>c['cut'])
    X=np.column_stack([c['c'][ix],np.ptp(power[:,312:],axis=1),power[:,-8:].mean(1)])
    # Keep the complete blind dispatch list separate from prediction status.
    seg=np.array([anon[k] for k in group])
    tbl=pd.DataFrame(dict(clock=tag,segment=seg,start=asdate(t),score_start=asdate(t+320),stop_exclusive=asdate(t+800)))
    tbl.to_csv(R/(tag+'_blind.csv'),index=False)
    coverage=counts(flag,t)>0
    hist=(np.searchsorted(flag,t+320)-np.searchsorted(flag,t))>0
    model=f[key][j]
    assert abs(f['blocks_'+key][j].mean(1)-model).max()<1e-10
    alarm=(abs(model)/b[:3]>b[3])
    alert=alarm.any(1)
    for subset,h in [('all',np.ones(len(t),bool)),('active',active)]:
        old=metrics[(metrics.clock==tag)&(metrics.subset==subset)&(metrics.model==key)].iloc[0]
        v=np.mean([alert[h&(seg==k)].mean() for k in np.unique(seg[h])])
        assert abs(v-old.bg)<1e-12 and h.sum()==old.windows
    # Document heading times are candidate pointers only. Never use them to set event labels.
    binidx=np.searchsorted(t,cue,side='right')-1
    delta=cue-t[np.maximum(binidx,0)]
    inwin=(binidx>=0)&(delta>=0)&(delta<800)
    label=np.where(inwin,np.where(delta<320,'history','score'),'outside')
    doc_score=counts(np.sort(cue),t)>0
    assert (label=='score').sum()==counts(np.sort(cue),t).sum()
    for n in range(len(cue)):
        k=binidx[n]
        links.append([tag,n,period.time[n],label[n],int(seg[k]) if inwin[n] else '',int(active[k]) if inwin[n] else '',int(alert[k]) if inwin[n] else ''])
    tbl['active']=active
    tbl['support']=support
    tbl['score_exceed']=alert
    for j0,sensor in enumerate('NPT'):tbl['exceed_'+sensor]=alarm[:,j0]
    tbl['filter_proxy']=coverage
    tbl['filter_history']=hist
    tbl['doc_heading_in_score']=doc_score
    tbl['status']=np.where(coverage|hist|doc_score,'C','U')
    tbl.to_csv(R/(tag+'_review.csv'),index=False)
    line=[]
    for no in range(1,31):
        h=seg==no
        ts=t[h&support]
        line.append(dict(clock=tag,segment=no,first=asdate(t[h].min()),last_end=asdate(t[h].max()+800),
           windows=h.sum(),support=(support&h).sum(),active=(active&h).sum(),
           alert=(h&alert).sum(),active_alert=(h&alert&active).sum(),filter_score=(h&coverage).sum(),
           filter_hist=(h&hist).sum(),max24=capacity(ts),heading=(doc_score&h).sum()))
    groups.extend(line)
    for name,h in [('all',np.ones(len(t),bool)),('active',active),('alert',alert),('active_alert',active&alert),
        ('not_alert',~alert),('regular_alert',alert&~active),('filter_score',coverage),('filter_history',hist),
        ('filter_any',hist|coverage),('doc_heading_score',doc_score),('priority_union',active|alert|coverage|hist),
        ('N',alarm[:,0]),('P',alarm[:,1]),('T',alarm[:,2]),('multi',alarm.sum(1)>=2)]:
        stats.append([tag,name,int(h.sum()),len(set(seg[h])),int((h&alert).sum()),int((active&h).sum()),int((h&support).sum())])
    for n in ('history','score','outside'):
        ix=label==n
        quality.append([tag,n,int(ix.sum()),int(period.present[ix].sum()),int(period.loaded[ix].sum())])
    return [(r['max24'],X[(seg==r['segment'])&support]/[200,2,.5,100,100]) for r in line]

for idx,tag in enumerate(['original','other']):cache.append(frame(tag,idx))
G=nx.Graph();G.add_nodes_from(range(30))
pairs=[]
for i,j in combinations(range(30),2):
    edge=[]
    for a in cache:
        edge.append(graph_size(a[i][1],a[j][1]) if min(a[i][0],a[j][0])>=3 else 0)
    if min(edge)>=3:G.add_edge(i,j)
    pairs.append([i+1,j+1,*edge])
picks=nx.max_weight_matching(G,maxcardinality=True)
# Independent maximum-cardinality certificate via binary integer programming.
from scipy.optimize import milp,Bounds,LinearConstraint
if G.size():
    inc=nx.incidence_matrix(G,oriented=False)
    sol=milp(c=-np.ones(G.size()),integrality=np.ones(G.size()),bounds=Bounds(0,1),constraints=LinearConstraint(inc,0,1))
    assert sol.success and abs(-sol.fun-len(picks))<1e-8
same=sum(all(c[i][0]>=3 and len(c[i][1])>=6 for c in cache) for i in range(30))
cap=sum(all(c[i][0]>=3 for c in cache) for i in range(30))
info=dict(roster=30,clocks=2,possible_sides=cap,eligible_edges=G.size(),nonsharing_upper=len(picks),
          online_necessary_only=same,both_clocks_incident=sum(G.degree(i)>0 for i in G))
pd.DataFrame(pairs,columns='earlier later original relaxed_shift'.split()).to_csv(R/'pairs.csv',index=False)
pd.DataFrame(groups).to_csv(R/'segments.csv',index=False)
pd.DataFrame(links,columns='clock cue_id time position segment active exceed'.split()).to_csv(R/'links.csv',index=False)
pd.DataFrame(stats,columns='clock set windows segments exceed active support'.split()).to_csv(D/'coverage.csv',index=False)
pd.DataFrame(quality,columns='clock slot headings observed loaded'.split()).to_csv(D/'heading.csv',index=False)
(D/'feasibility.json').write_text(json.dumps(info,indent=2)+'\n')
print(info)
print((D/'coverage.csv').read_text())
print((D/'heading.csv').read_text())

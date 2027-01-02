"""Necessary timing and operating-condition constraints only. No detector output, event labels or response columns."""
from itertools import combinations
from pathlib import Path
import json
import numpy as np
import networkx as nx
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
assert __debug__
here=Path(__file__).resolve().parent
u=np.load('runs/anchor01/starts.npz')
t,p,g,s=[u[k] for k in ('t','p','g','support')]
assert np.diff(np.sort(t)).min()>=900
assert np.bincount(p).tolist()==[8719,7859,17708,17652]
sets=[set(g[p==j]) for j in range(4)]
assert list(map(len,sets))==[27,17,30,30] and sets[2]==sets[3] and len(set.union(*sets))==74
tol=np.array([200.,2.,.5,100.,100.])
ids=sorted(sets[2],key=lambda i:t[g==i].min())
X=np.empty((len(t),5))
for clock,name in enumerate(['episodes','offset'],2):
    sel=p==clock
    with np.load('runs/s46_codex/'+name+'.npz') as f:
        i=np.flatnonzero(f['p']==2)
        assert np.array_equal(f['t'][i],t[sel]) and np.array_equal(f['g'][i],g[sel])
        # Only the power channel is used. Same as the frozen capacity audit.
        power=f['x'][i,:,0].astype(float)
        X[sel]=np.c_[f['c'][i],np.ptp(power[:,312:],axis=1),power[:,-8:].mean(1)]
assert np.isfinite(X[p>=2]).all()
day=86400
def build(i):
    z=np.flatnonzero((g==i)&s)
    z=z[np.argsort(t[z])]
    start=t[g==i].min();stop=t[g==i].max()+800
    ts=t[z];k=p[z]
    lo=np.arange(len(z))
    hi=np.searchsorted(ts,ts+day-800,side='right')
    spans=[(int(l),int(h)) for l,h in zip(lo,hi) if (l==0 or hi[l-1]<h) and h-l>=6]
    spans=[(l,h) for l,h in spans if all((k[l:h]==q).sum()>=3 for q in [2,3])]
    prev=(int(np.searchsorted(ts,stop-day)),len(z))
    post=(0,int(np.searchsorted(ts,start+day-800,side='right')))
    loose=all(any((k[l:h]==q).sum()>=3 for l,h in zip(lo,hi)) for q in [2,3])
    return dict(z=z,ts=ts,c=k,start=start,stop=stop,spans=spans,prev=prev,post=post,loose=loose)
views=[build(i) for i in ids]
assert all(a['stop']<=b['start'] for a,b in zip(views,views[1:]))
def graph(tr,tc):
    x=X[tr['z']];y=X[tc['z']]
    m=cKDTree(x/tol).sparse_distance_matrix(cKDTree(y/tol),1.0000000001,p=np.inf,output_type='coo_matrix')
    l,r=m.row,m.col
    ok=np.all(abs(x[l]-y[r])<=tol*(1+1e-11),axis=1)
    return [(l[ok&(tr['c'][l]==c)&(tc['c'][r]==c)],r[ok&(tr['c'][l]==c)&(tc['c'][r]==c)]) for c in [2,3]]
def match(x,y):
    if len(x)<3 or len(set(x))<3 or len(set(y))<3:return False
    a,b=np.unique(x,return_inverse=True)[1],np.unique(y,return_inverse=True)[1]
    mat=csr_matrix((np.ones(len(a)),(a,b)))
    return (maximum_bipartite_matching(mat,perm_type='column')>=0).sum()>=3
def admits(edges,L,R):
    for x,y in edges:
        a=(x>=L[0])&(x<L[1])&(y>=R[0])&(y<R[1])
        if not match(x[a],y[a]):return False
    return True
def free(edges,A,B):
    # For each possible common left day, keep all valid right edges.
    # A common right day must cover at least three distinct right vertices in each clock.
    if len(A)>len(B):return free([(y,x) for x,y in edges],B,A)
    B=np.array(B,dtype=int).reshape(-1,2)
    for l,h in A:
        remain=[];valid=np.ones(len(B),bool)
        for x,y in edges:
            a=(x>=l)&(x<h)
            if a.sum()<3 or len(np.unique(x[a]))<3:break
            remain.append((x[a],y[a]))
            q=np.unique(y[a])
            valid &= np.searchsorted(q,B[:,1])-np.searchsorted(q,B[:,0])>=3
            if not valid.any():break
        if len(remain)==2:
            for b in B[valid]:
                if admits(remain,(l,h),b):return True
    return False
def summary(E):
    G=nx.Graph();G.add_nodes_from(range(30));G.add_edges_from(E)
    max_n=len(nx.max_weight_matching(G,maxcardinality=True))
    if E:
        inc=nx.incidence_matrix(G,oriented=False)
        sol=milp(c=-np.ones(len(E)),integrality=np.ones(len(E)),bounds=Bounds(0,1),constraints=LinearConstraint(inc,0,1))
        assert sol.success and abs(max_n+sol.fun)<1e-7
    return dict(pairs=len(E),segments=sum(G.degree(j)>0 for j in G),disjoint=max_n)
loose=[];anytime=[];gap=[]
for i,j in combinations(range(30),2):
    a,b=views[i],views[j]
    if not a['loose'] or not b['loose']:continue
    E=graph(a,b)
    if not all(match(x,y) for x,y in E):continue
    loose.append((i,j))
    if free(E,a['spans'],b['spans']):anytime.append((i,j))
    if admits(E,a['prev'],b['post']):gap.append((i,j))
assert set(gap)<=set(anytime)<=set(loose)
result=dict(all_pairs=435,common_day_sides=sum(bool(v['spans']) for v in views),loose=summary(loose),
            common_day=summary(anytime),between=summary(gap),
            adjacent=summary([(i,j) for i,j in gap if j==i+1]))
assert result['loose']==dict(pairs=179,segments=22,disjoint=11)
Path('runs/intake01/time_edges.json').write_text(json.dumps([loose,anytime,gap]))
(here/'capacity.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)

"""Conditional closure of three differential readings. Uses aggregate arrays only."""
import json
from pathlib import Path
import numpy as np
assert __debug__
here=Path(__file__).resolve().parent
d=np.load('runs/intake01/acquired.npz')
a=np.load('runs/anchor01/starts.npz')
tr=a['p']==0
fit=np.load('runs/s46_codex/episodes.npz')
t,g=a['t'][tr],a['g'][tr]
fold=fit['folds'][fit['p']==0]
assert np.array_equal(t,fit['t'][fit['p']==0]) and np.array_equal(g,fit['g'][fit['p']==0])
load=d['load'];q=d['quiet']
assert np.isin(load[:,0],t).all() and np.diff(load[:,0]).min()>=800
assert (np.diff(q[:,0])>=300).all()
idx=np.searchsorted(t,load[:,0])
assert np.array_equal(load[:,0],t[idx])
sg=g[idx];f=fold[idx];eps=1e-9
def overlap(l,u,b):
    left=np.sort(l)-b-eps
    right=np.sort(u)+b+eps
    return int(max(np.arange(1,len(l)+1)-np.searchsorted(right,left,side='left')))
def band(z):
    l,u=z[:,1],z[:,3]
    n=len(z);target=(95*n+99)//100
    base=overlap(l,u,0)
    lo,hi=0.,max(0.,(max(l)-min(u))*.5)
    if base>=target:hi=0.
    else:
        for _ in range(55):
            mid=(lo+hi)*.5
            if overlap(l,u,mid)>=target:hi=mid
            else:lo=mid
        assert overlap(l,u,hi+1.e-10)>=target and overlap(l,u,max(0,hi-1.e-10))<target
    return base,hi
def q3(x):return np.quantile(x,[.25,.5,.75]).tolist() if len(x) else None
def summary(z):
    l,m,u=z[:,1:4].T
    return dict(n=len(z),below=int((u<-eps).sum()),above=int((l>eps).sum()),
       contains=int(((u>=-eps)&(l<=eps)).sum()),closure_q=q3(m),width_q=q3(u-l))
segments=[]
for k in np.unique(sg):
    z=load[sg==k]
    n,w=band(z)
    assert len(set(f[sg==k]))==1
    segments.append(dict(fold=int(f[sg==k][0]),**summary(z),const_max=n,width95=w))
def block(qset,seg):
    d=summary(qset)
    for field in ['below','above','contains','const_max']:
        d[field+'_eq']=float(np.mean([v[field]/v['n'] for v in seg]))
    d['segments']=len(seg)
    d['const_reaches95']=sum(v['const_max']*100>=v['n']*95 for v in seg)
    d['const_reaches_all']=sum(v['const_max']==v['n'] for v in seg)
    d['width95_q']=q3([v['width95'] for v in seg])
    d['closure_med_q']=q3([v['closure_q'][1] for v in seg])
    return d
result={'fit':block(load,segments),'folds':[block(load[f==j],[r for r in segments if r['fold']==j]) for j in range(4)]}
# Sort all candidate links by gap, then the earlier anchor, then the quiet time.
links=[]
for k in np.unique(sg):
    tr0=t[g==k].min();tr1=t[g==k].max()+800
    for side,gap in enumerate([tr0-(q[:,0]+300),q[:,0]-tr1]):
        for i in np.flatnonzero((gap>=0)&(gap<=86400)):
            links.append((gap[i],(tr0,tr1)[side],q[i,0],k,side,i))
used=set();pairs={}
for _,_,_,k,side,i in sorted(links):
    if (k,side) not in pairs and i not in used:
        pairs[k,side]=i
        used.add(i)
def direction(x,y):
    return 1 if x[1]>y[3]+eps else -1 if x[3]<y[1]-eps else 0
quiet=dict(candidates=len(q),used=len(used),both=sum((k,0) in pairs and (k,1) in pairs for k in set(sg)))
for j,key in enumerate(('before','after')):
    matched=[(load[sg==k][(0,-1)[j]],q[i]) for (k,side),i in pairs.items() if side==j]
    s=[direction(x,y) for x,y in matched]
    quiet[key]=dict(n=len(s),load_lower=s.count(-1),load_higher=s.count(1),overlap=s.count(0),
        low_closure_q=q3([y[2] for x,y in matched]),loaded_minus_low_q=q3([x[2]-y[2] for x,y in matched]))
both=[direction(q[pairs[k,1]],q[pairs[k,0]]) for k in set(sg) if (k,0) in pairs and (k,1) in pairs]
quiet['after_vs_before']=dict(lower=both.count(-1),higher=both.count(1),overlap=both.count(0))
result['low_speed']=quiet
Path('runs/intake01/details.json').write_text(json.dumps(dict(segments=segments,matched=[[int(k),int(side),int(i)] for (k,side),i in pairs.items()])))
(here/'closure.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
print('all',result['fit'])
print('fold below, above, const_max, width',[(v['below'],v['above'],v['const_reaches95'],v['width95_q'][1]) for v in result['folds']])
print(quiet)

"""Reconstruct the start level at the original clocks without querying for new records."""
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
R=Path('runs/anchor01')
A=Path('runs/s46_codex')
S=Path('runs/s55_codex')
amp=np.array([20.,5.,1.])
def arrays():
    parts=[]
    for idx,name in enumerate(('episodes','offset')):
        a=np.load(A/(name+'.npz'))
        m=a['p']<3
        x=a['x'][m,:320].copy()
        p=a['p'][m]
        if idx:assert (p==2).all()
        parts.append(dict(t=a['t'][m],g=a['g'][m],c=a['c'][m],active=a['active'][m],h=x,
                          p=p+idx,i=np.flatnonzero(m)))
    return {k:np.concatenate([v[k] for v in parts]) for k in parts[0]}
def absolute(a):
    # Only use the last eight history seconds. No observation-period measurements.
    t=a['t'][:,None]+np.arange(312,320)
    m=t.astype('datetime64[s]').astype('datetime64[M]').astype(str)
    b=np.empty(t.shape+(19,))
    for month in np.unique(m):
        raw=np.load('runs/s23_codex/monthly/'+month.replace('-','')+'.npy',mmap_mode='r')
        take=m==month
        j=np.searchsorted(raw[:,0],t[take])
        b[take]=raw[j]
    assert np.array_equal(t,b[:,:,0]) and np.isfinite(b).all()
    temp=b[:,:,7:9].mean(2)
    y=np.stack([b[:,:,5]/np.sqrt((temp+273.15)/288.15),b[:,:,6]*1000,b[:,:,-8:].mean(2)],2)
    level=y.mean(1)
    c=np.stack([b[:,:,2].mean(1),temp.mean(1),b[:,:,9].mean(1)],1)
    err0=abs(c-a['c']).max()
    err1=abs(y-level[:,None]-a['h'][:,-8:,1:]).max()
    print('recovered workpoint/level-relative error',err0,err1,flush=True)
    assert err0<.002 and err1<.003
    # Check both signs before centering, in each sensor's reporting units.
    err=0
    for scale in (1,-1):
        u=y+scale*amp
        err=max(err,float(abs(u-u.mean(1,keepdims=True)-y+level[:,None]).max()))
        assert abs(u.mean(1)-level-scale*amp).max()<1e-8
    assert err<1e-8
    return level,np.array([err0,err1,err])

def main():
    assert not (R/'starts.npz').exists()
    a=arrays()
    p,t,g=a['p'],a['t'],a['g']
    assert (np.bincount(p)==[8719,7859,17708,17652]).all()
    assert np.diff(np.sort(t)).min()>=900
    assert t[p==0].max()+800<=t[p==1].min() and t[p==1].max()+800<=t[p>=2].min()
    src=np.load('runs/s36_codex/bench.npz')
    assert not set(src['g'][src['p']==0])&set(g[p>0]) and not set(g[p==1])&set(g[p>1])
    x=a['c']/[200.,2.,.5]
    count=np.sum([cKDTree(x[(p==0)&(g==u)]).query(x,p=np.inf)[0]<=1 for u in np.unique(g[p==0])],0)
    for phase,tag in enumerate(('sealed','original','other'),1):
        r=np.load(S/(tag+'.npz'))
        ix=slice(None) if phase==1 else r['phase']==2
        assert np.array_equal(r['i'][ix],a['i'][p==phase])
        assert np.array_equal(r['g'][ix],g[p==phase])
        if phase>1:assert np.array_equal(r['active'][ix],a['active'][p==phase])
    level,err=absolute(a)
    print('support counts',np.bincount(p[count>=3]))
    np.savez(R/'starts.npz',**a,support=count>=3,y0=level,error=err)
if __name__=='__main__': main()

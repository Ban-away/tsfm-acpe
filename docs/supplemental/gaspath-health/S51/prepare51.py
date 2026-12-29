"""Cross-fit a position matrix without touching the target fold even through power coefficients."""
from common51 import *
from split45 import estimate,apply
from fit46 import pieces
from itertools import combinations

def main():
    ready()
    guard=lock('prepare')
    if (R/'complete.npz').exists():
        a=fit_data()
        for k in range(4):fold(k,a)
        assert str(np.load(R/'complete.npz')['source'])==prep_sig()
        print('Preparation already verified')
        return
    d=old.sample('original')
    b=old.sample('other')
    fit=prev.check_partition(d,b)
    del b
    f,g=d['folds'][fit],d['g'][fit]
    assert set(f)==set(range(4))
    # Remove all calibration and evaluation rows before creating the design.
    d={k:d[k][fit] for k in ['x','driver','c']}
    a,_,z,v,y=pieces(d)
    xp={k:d[k][:,:320] if k=='x' else d[k] for k in ('x','c')}
    h=inputs(d,np.arange(len(fit)))
    assert a.shape==(8719,38) and v.shape==y.shape==z.shape==(8719,30,3)
    with np.load('runs/s36_codex/bench.npz') as data:
        fit0=np.flatnonzero(data['p']==0)
        q={k:data[k][fit0] for k in ['x','c','g']}
    with np.load('runs/s44_codex/basis.npz') as data:Y=data['Y'][fit0]
    with np.load('runs/s45_codex/path.npz') as data:K,B=data['K'],data['B']
    groups=np.unique(q['g'])
    assert len(groups)==28 and set(g)<=set(groups)
    fq=np.searchsorted(groups,q['g'])%4
    assert np.array_equal(f,np.searchsorted(groups,g)%4)
    def mapping(t):
        knots=np.quantile(q['c'][t,0],[.2,.4,.6,.8])
        return knots,estimate(q,Y,t,knots)
    def driver(ix,coef):
        return np.concatenate([apply(xp,ix[i:i+192],*coef).astype('f') for i in range(0,len(ix),192)])
    hist=np.empty((4,len(f),320,3),np.float32)
    seen=np.zeros((4,len(f)),int)
    checks=[]
    for k in range(4):
        test=np.flatnonzero(f==k)
        train=np.flatnonzero(f!=k)
        with np.load(old.R/f'fold{k}.npz') as s:
            assert np.array_equal(fit[train],s['train']) and np.array_equal(fit[test],s['test'])
        t=np.flatnonzero(fq!=k)
        assert not set(q['g'][t])&set(g[test])
        m=mapping(t)
        gap=max(abs(m[0]-K[k]).max(),abs(m[1]-B[k]).max())
        resid=abs(d['driver'][test,:320]-driver(test,m)).max()
        assert gap<1e-8 and resid<.001
        checks.append([k,len(train),len(test),len(set(g[train])),len(set(g[test])),len(t),gap,resid,0])
    write('split',checks,'fold source_windows target_windows source_groups target_groups map_windows map_error driver_error overlap')
    rows=[]
    for k,j in combinations(range(4),2):
        t=np.flatnonzero((fq!=k)&(fq!=j))
        allowed=set(q['g'][t])
        assert len(allowed)==14
        assert not allowed&set(g[(f==k)|(f==j)])
        m=mapping(t)
        for outer,inner in ((k,j),(j,k)):
            ix=np.flatnonzero(f==inner)
            valid=np.flatnonzero(f==outer)
            assert not set(g[ix])&set(g[valid])
            assert not allowed&(set(g[ix])|set(g[valid]))
            hist[outer,ix]=xp['x'][ix,:,1:]-driver(ix,m)
            seen[outer,ix]+=1
            rows.append([outer,inner,len(t),len(allowed),len(ix),len(valid),0,0])
        print('held folds excluded',k,j,len(t),len(allowed),flush=True)
    assert np.array_equal(seen,np.arange(4)[:,None]!=f)
    write('nested',rows,'outer inner map_windows map_groups source_windows target_windows outer_overlap inner_overlap')
    # Retain only within-workspace inputs. On interruption allow validated reuse only.
    def persist(name,**arrays):
        path=R/name
        arrays.update(source=prep_sig())
        if path.exists():
            with np.load(path) as p:assert all(np.array_equal(p[k],u) for k,u in arrays.items())
        else:save(path,**arrays)
    persist('design.npz',fit=fit,g=g,fold=f,h=h,a=a,z=z,v=v,y=y)
    for k in range(4):
        tr=np.flatnonzero(f!=k)
        te=np.flatnonzero(f==k)
        assert np.isfinite(hist[k,tr]).all()
        persist(f'inputs{k}.npz',train=tr,test=te,history=hist[k,tr])
    save(R/'complete.npz',source=prep_sig())
    print('PREPARED',len(f),len(set(g)),flush=True)
if __name__=='__main__':main()

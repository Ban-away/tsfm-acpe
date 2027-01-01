"""Development-only verification of a measured relation in the fuel supply path."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
D=Path('reports/s64_codex')
R=Path('runs/s64_codex')
def source():
    assert __debug__ and hashlib.sha256((D/'protocol.md').read_bytes()).hexdigest()=='ac81c3ebb81f369b1797ed5c1cc6c9e17d6ab0f30650cc20a35560f02917378a'
    d=np.load('runs/s46_codex/episodes.npz')
    u=np.load(R/'fit.npz')
    x,t,g,fold,h=[u[k] for k in ('x','t','g','fold','active')]
    ix=d['p']==0
    for a,k in [(t,'t'),(g,'g'),(fold,'folds'),(h,'active')]:
        assert np.array_equal(a,d[k][ix])
    assert not set(g)&set(d['g'][~ix]) and t.max()+800<=d['t'][~ix].min()
    assert x.shape==(8719,31,8) and np.isfinite(x).all()
    assert np.diff(t).min()>=1800 and ((t+800)%1800==0).all()
    assert len(np.unique(g))==27 and h.sum()==210 and len(np.unique(g[h]))==21
    assert all(len(set(fold[g==k]))==1 for k in set(g))
    assert (x[:,:,1:3]>x[:,:,3:5]).all() and (x[:,:,3:5]>0).all()
    assert (x[:,:,5]>-273.15).all() and (x[:,:,6]>=0).all() and (x[:,:,6]<=100).all()
    assert (x[:,:,7]>0).all() and np.std(x[:,:,6])>0
    return x,t,g,fold,h

def validate(x,t):
    att=np.concatenate([np.load(p) for p in sorted(R.glob('fit?????.npy'))])
    assert np.array_equal(att[:,:,6:],x)
    assert np.all(att[:,:,0]==t[:,None]) and np.all(att[:,:,1]==np.arange(31))
    assert np.all(att[:,:,2:5]==16) and np.all(att[:,:,5]==0)
    # Check all 496 s per window, including any month boundary.
    tick=t[:,None]+np.arange(304,800)
    data=np.empty((len(t),496,2))
    months=tick.astype('datetime64[s]').astype('datetime64[M]')
    for month in np.unique(months):
        a=np.load('runs/s23_codex/monthly/'+str(month).replace('-','')+'.npy',mmap_mode='r')
        use=months==month
        pos=np.searchsorted(a[:,0],tick[use])
        assert np.array_equal(a[pos,0],tick[use])
        data[use]=a[pos,2:4]
    err=abs(data.reshape(len(t),31,16,2).mean(2)-x[:,:,[0,7]]).max((0,1))
    print('time and cached power/flow checked',len(t)*496,err)
    assert max(err)<1e-5
    return err

def avg(z,g):
    return np.stack([z[g==k].mean(axis=0) for k in np.unique(g)])
def scale(x,w):
    mu=w@x
    sd=np.sqrt(w@((x-mu)**2))
    assert sd.min()>0
    return (x-mu)/sd,mu,sd
def features(x,p):
    a=x[:,:,0]; temp=x[:,:,5]
    up=x[:,:,1:3].mean(2) if p==0 else x[:,:,p]
    down=x[:,:,3:5].mean(2) if p==0 else x[:,:,p+2]
    z=np.stack([a,up,down,temp],2)
    b=np.concatenate([z[:,:-1],np.diff(z,axis=1)],2).reshape(-1,8)
    return b,np.diff(x[:,:,6],axis=1).flatten(),np.diff(x[:,:,7],axis=1).flatten()

def result(x,g,fold,h,p):
    a,d,y=features(x,p)
    err=np.full((len(y),2),np.nan)
    folds=[]
    for k in range(4):
        ho=fold==k;ev=ho&h;test=ho.repeat(30)
        seg=g.repeat(30)
        assert not set(seg[test])&set(seg[~test])
        _,ix,n=np.unique(seg,return_inverse=True,return_counts=True)
        w=(~test)/n[ix]; w/=w.sum()
        z,_,_=scale(a,w)
        j,l=np.triu_indices(8)
        A,mu,sd=scale(np.column_stack([z,z[:,j]*z[:,l],d]),w)
        assert A.shape[1]==45
        rhs=A.T@(w*(y-w@y)); gram=A.T@(w[:,None]*A)
        for arm,m in enumerate([44,45]):
            coef=np.linalg.solve(gram[:m,:m]+.0053*np.eye(m),rhs[:m])
            err[test,arm]=np.abs(y[test]-w@y-A[test,:m]@coef)
        v=avg(err.reshape(-1,30,2)[ev].mean(1),g[ev]).mean(0)
        folds.append([p,k,ho.sum(),ev.sum(),len(set(g[ev])),coef[-1]/sd[-1],*v,1-v[1]/v[0]])
    assert np.isfinite(err).all()
    rows=[]
    for key,b in [('active',h),('all',np.ones(len(g),bool))]:
        v=avg(err.reshape(-1,30,2).mean(1)[b],g[b])
        idx=np.random.default_rng(4601).integers(len(v),size=(5000,len(v)))
        lo,hi=np.quantile((v[:,1]-v[:,0])[idx].mean(1),[.025,.975])
        u=v.mean(0)
        rows.append([p,key,b.sum(),len(v),*u,1-u[1]/u[0],u[1]-u[0],lo,hi,(v[:,1]<v[:,0]).sum()])
    return rows,folds
if __name__=='__main__':
    x,t,g,fold,h=source();dif=validate(x,t)
    all_rows=[];all_folds=[]
    for p in [0,1,2]:
        a,b=result(x,g,fold,h,p);all_rows+=a;all_folds+=b
    summary=pd.DataFrame(all_rows,columns='pair scope windows groups base plus gain delta lo hi better'.split())
    cv=pd.DataFrame(all_folds,columns='pair fold windows active groups slope base plus gain'.split())
    summary.to_csv(D/'relation.csv',index=False);cv.to_csv(D/'folds.csv',index=False)
    main=summary.iloc[0]
    ok=main.gain>=.03 and main.hi<0 and (cv.loc[cv.pair==0,'gain']>0).all() and (cv.loc[cv.pair==0,'slope']>0).all() and (summary.loc[summary.scope=='active','gain']>0).all()
    rec=dict(windows=len(t),seconds=len(t)*496,power_check=dif[0],flow_check=dif[1],pressure_ok=True,gate=bool(ok))
    (D/'check.json').write_text(json.dumps(rec,indent=2)+'\n')
    print(summary.to_string(index=False));print(cv.iloc[:4].to_string(index=False));print('GATE',ok)

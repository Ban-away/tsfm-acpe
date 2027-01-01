"""G0i. No parameter re-estimation, threshold fitting or network passes.
Separate two archived network columns using only fit-period OOF features."""
import os, json, fcntl
from pathlib import Path
import numpy as np
import common55 as old
import common54 as s
from monitor55 import sig
from collections import Counter

D=Path('runs/g0i')
FAMS=('tcn','rand')
SEEDS=(42,123,789)
CH=('speed','pressure','temp','joint')
SCALE=np.array([20.,5.,1.])
T='parallel_pre'
STORED=(T,'tail','tcn_ensemble')
audit=Counter()
def check(label,x,y,tol=1e-8):
    x,y=np.asarray(x),np.asarray(y)
    assert x.shape==y.shape,(label,x.shape,y.shape)
    err=float(np.max(np.abs(x-y)))
    assert err<tol,(label,err)
    audit[label]=max(err,audit[label])
    audit[label+'_n']+=1



from scipy.linalg import svd
from common58 import raw
from pathlib import Path
keys=(T,)+tuple(f+str(j) for f in FAMS for j in SEEDS)
cuts=(1.e-10,1.e-6)


def freeze():
    old.setup(True)
    old.check_partition()
    a=s.fitted_data()
    assert np.array_equal(np.unique(a['fold']),np.arange(4))
    for tab in ('oof','late0','late1'):
        frame=old.csv(s.D,tab)
        assert frame.error.max()<.003
        assert len(frame)==(40 if tab=='oof' else 6)
    k=old.csv(s.D,'oof').set_index(['model','fold'])
    for m in keys:
        for j in range(4):
            n=(a['fold']==j).sum()
            assert k.loc[(m,j),'windows']==n
            if m.startswith('tcn'):assert k.loc[(m,j),'probes']==13
    Z=np.stack([raw(m,a) for m in keys],axis=-1).astype(float)
    assert Z.shape==(2,8719,30,3,7) and np.isfinite(Z).all()
    g=a['g']; w=s.old.weights(g)
    assert len(np.unique(g))==27 and abs(w.sum()-1)<1.e-10
    assert max(abs(w[g==i].sum()-1/27) for i in np.unique(g))<1e-10
    stats={};scale=np.empty((3,30,61));center=scale.copy()
    beta=np.empty((2,3,30,62,2,len(keys)))
    ratios=np.zeros((2,3,30,2,len(keys)))
    ranks=np.zeros((2,3,30),int)
    for j,ch in enumerate(CH[:3]):
        h,col=s.design(a,None,j,'tail')
        for t in range(30):
            x=np.c_[h,col[:,t]].astype(float)
            center[j,t]=w@x
            scale[j,t]=np.sqrt(w@(x-center[j,t])**2).clip(1e-8)
            A=np.c_[np.ones(len(g)),(x-center[j,t])/scale[j,t]]
            assert A.shape==(8719,62)
            u,d,vt=svd(np.sqrt(w[:,None])*A,full_matrices=False,lapack_driver='gesdd')
            z=Z[:,:,t,j,:].transpose(1,0,2).reshape(len(g),-1)
            var=w@(z-w@z)**2
            assert np.all(var>1e-20)
            y=np.sqrt(w[:,None])*z
            for index,rcond in enumerate(cuts):
                n=int((d>d[0]*rcond).sum())
                ranks[index,j,t]=n
                coeff=vt[:n].T@((u[:,:n].T@y)/d[:n,None])
                resid=z-A@coeff
                # Independently use the left singular basis for the projection.
                check('reprojection',np.sqrt(w[:,None])*(A@coeff),u[:,:n]@(u[:,:n].T@y))
                check('orthogonal',u[:,:n].T@(np.sqrt(w[:,None])*resid),np.zeros((n,z.shape[1])))
                q=w@resid**2/var
                assert np.min(q)>=0 and np.max(q)<1.0000001
                ratios[index,j,t]=q.reshape(2,len(keys))
                beta[index,j,t]=coeff.reshape(62,2,len(keys))
    for v,cut in enumerate(cuts):
        stats[str(cut)]={ch:dict(rank=ranks[v,j].tolist(),
            residual_variance={m:{kind:ratios[v,j,:,r,mi].tolist() for r,kind in enumerate(('fine','slow'))}
                                for mi,m in enumerate(keys)}) for j,ch in enumerate(CH[:3])}
    for x in (beta,center,scale):x.flags.writeable=False
    print('fit-only projection sealed',ranks.min(),ranks.max(),flush=True)
    return beta,center,scale,stats


def projected(A,mask,params):
    beta,mu,sd=params
    n=mask.sum()
    out=np.empty((2,n,30,3,2,len(keys)))
    for j in range(3):
        h,z=s.design(A,None,j,'tail')
        for b in range(30):
            x=np.c_[h[mask],z[mask,b]].astype(float)
            U=np.c_[np.ones(n),(x-mu[j,b])/sd[j,b]]
            out[:,:,b,j]=(U@beta[:,j,b].reshape(2,62,-1)).reshape(2,n,2,len(keys))
    return out

def recover(tag,params):
    """Build only predictions already defined by the fixed S54 coefficients."""
    d=s.old.sample(tag)
    i=s.select(d,tag)
    assert np.array_equal(i,np.flatnonzero(d['p']>=2))
    hi=np.ptp(d['x'][i,312:,0].astype(float),axis=1)>d['cut']
    assert np.array_equal(hi,d['active'][i])
    mask=hi & (d['p'][i]==2)
    g=d['g'][i][mask]
    assert (len(g),len(np.unique(g)))=={'original':(533,30),'other':(504,29)}[tag]
    with np.load(old.R/(tag+'.npz')) as archive:
        assert str(archive['src'])==sig()
        for name,expected in [('i',i),('g',d['g'][i]),('phase',d['p'][i]),('active',hi)]:
            assert np.array_equal(archive[name],expected)
        v=d['driver'][i]
        x=d['x'][i].copy()
        y=x[:,320:,1:].astype(float).reshape(-1,30,16,3).mean(2)-v[:,320:].astype(float).reshape(-1,30,16,3).mean(2)
        x[:,320:,1:]=0
        a,long,z,q,_=s.pieces(dict(x=x,driver=v,c=d['c'][i]))
        h=x[:,:320,1:]-v[:,:320]
        assert np.array_equal(h,s.inputs(d,i)) and not x[:,320:,1:].any()
        aa=dict(a=a,long=long,z=z,v=q,h=h)
        with np.load(s.old.R/'head_tail.npz') as f:
            b=f['beta']
            assert b.shape==(3,30,62)
            baser=y-f[tag][i]
        check('history',baser,y-s.apply(aa,None,'tail',b))
        check('tail_blocks',baser,archive['blocks_tail'])
        check('tail_mean',baser.mean(1),archive['tail'])
        fitZ=projected(aa,mask,params)
        e=archive['blocks_tail'][mask]
        saved=dict(g=g,e=e)
        for mi,m in enumerate(keys):
            net=s.fixed_net(tag,i,m)
            q=s.readfit(m)['beta']
            r=y-s.apply(aa,net,m,q)
            check('S55mean',r.mean(1),archive[m])
            if m==T:
                check('S55blocks',r,archive['blocks_'+T])
                r=archive['blocks_'+T]
            L=np.empty_like(e)
            for j in range(3):
                h,col=s.design(aa,None,j,'tail')
                db=q[j,:,:62]-b[j]
                L[:,:,j]=db[:,0]+h[mask]@db[:,1:55].T+np.einsum('ntk,tk->nt',col[mask],db[:,55:])
            Z=net[:,mask].transpose(1,2,3,0).astype(float)
            coef=q[:,:,62:].transpose(1,0,2)
            P=L[None]+np.sum(fitZ[...,mi]*coef,axis=-1)
            N=np.sum((Z[None]-fitZ[...,mi])*coef,axis=-1)
            for idx in range(2):
                check('exact_recovery',P[idx]+N[idx],e-r[mask])
            saved[m]=np.stack([P,N])
        for fam in FAMS:
            name=fam+'_ensemble'
            avg=sum(saved[fam+str(seed)]/3 for seed in SEEDS)
            rem=e-avg[:,0].sum(0)
            check('ensemble_mean',rem.mean(1),archive[name][mask])
            if name=='tcn_ensemble':check('ensemble_block',rem,archive['blocks_'+name][mask])
        return saved


def main():
    lock=(D/'project.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert __debug__ and not (D/'partition.npz').exists()
    params=freeze()
    payload={}
    for tag in s.tags:
        payload.update({tag+'_'+m:v for m,v in recover(tag,params[:3]).items()})
    result=Path(os.environ['GASPATH_SCRATCH'])/'partition.npz'
    np.savez(result,**payload,checks=json.dumps(audit),projection=json.dumps(params[3]),
             stamp=s.old.sig('reports/g0i/project.py','reports/g0i/protocol.md',s.R/'frozen.npz'))
    os.link(result,D/result.name)
    print('Components reconstructed',dict(audit))


if __name__=='__main__': main()

"""Numerical and independent index audits. No network refit and no sampling of a new cohort."""
import json
from common import *
from score import inputs
from scipy.linalg import lstsq
from physics import cache


def stability():
    # Independent donor-by-donor box counts using Euclidean-free comparisons on the S20 cache.
    with np.load('runs/s20_codex/stable.npz') as d:
        g,_,_,p,_=d['a'].T
        a=d['hist'][:,-30:,:3].mean(1)
    table=json.loads((out/'span.json').read_text())
    for row in table:
        prev,now=map(int,row['pair'].split('-'))
        i=np.flatnonzero(p==now)
        cols=[]
        for h in np.unique(g[p==prev]):
            v=a[(p==prev)&(g==h)]
            ok=np.zeros(len(i),bool)
            for j in range(0,len(i),256):
                x=a[i[j:j+256]]
                b=(abs(x[:,None,0]-v[None,:,0])<=200)&(abs(x[:,None,1]-v[None,:,1])<=2)
                ok[j:j+len(x)]=(b&(abs(x[:,None,2]-v[None,:,2])<=.5)).any(1)
            cols.append(ok)
        R=np.stack(cols,1).astype(int)
        mask=R.sum(1)>=3
        assert mask.sum()==row['matched']
        span=both=common=0
        for h in np.unique(g[i][mask]):
            subset=mask&(g[i]==h)
            x=a[i[subset]]
            if np.ptp(x[:,0])<=400: continue
            span+=1
            j,k=np.where(x[:,None,0]-x[None,:,0]>400)
            yes=(abs(x[j,1:]-x[k,1:])<=[2,.5]).all(1)
            both+=bool(yes.any())
            shared=(R[subset][j[yes]]*R[subset][k[yes]]).sum(1)
            common+=bool((shared>=3).any())
        assert [span,both,common]==[row['span'],row['environment'],row['shared']]
        assert common==row['bilateral']==0


def qr(h,y,train,g):
    a=h[train]
    _,rev,n=np.unique(g[train],return_inverse=True,return_counts=True)
    wt=(1./n[rev])/len(n)
    mu=np.average(a,axis=0,weights=wt)
    z=(h-mu)/np.sqrt(np.average((a-mu)**2,axis=0,weights=wt)).clip(1e-8)
    z=np.column_stack([np.ones(len(g)),z])
    penalty=np.diag(np.r_[0.,np.sqrt(.0053)*np.ones(h.shape[1])])
    B=np.vstack([z[train]*np.sqrt(wt[:,None]),penalty])
    Y=np.concatenate([y[train]*np.sqrt(wt),np.zeros(z.shape[1])])
    return z@lstsq(B,Y,lapack_driver='gelsy')[0]


def main():
    stability()
    g,f,active,Y,A,q,h,nets=inputs()
    with np.load(out/'predictions.npz') as data:y=dict(data)
    outcomes=json.loads((out/'outcomes.json').read_text())
    err=0.
    for k in range(4):
        tr=f!=k
        for j in [0,5,29]:
            pred=qr(A[:,j],Y[:,j],tr,g)
            err=max(err,abs(pred[~tr]-y['physical'][~tr,j]).max())
            for m in ['common','linear',*nets]:
                a=h if m=='common' else np.c_[h,q if m=='linear' else nets[m][:,j]]
                z=pred+qr(a,Y[:,j]-pred,tr,g)
                err=max(err,abs(z[~tr]-y[m][~tr,j]).max())
    assert err<1e-7,err
    gap=0.
    for scope,idx,B in [('first96',np.arange(len(g)),6),('active480',np.where(active)[0],30),
                        ('all480',np.arange(len(g)),30)]:
        keys,inv,n=np.unique(g[idx],return_inverse=True,return_counts=True)
        w=1./(n[inv]*len(n))
        for name,pred in y.items():
            val=w@np.abs(Y[idx,:B]-pred[idx,:B]).mean(1)
            gap=max(gap,abs(val-outcomes[scope]['MAE'][name]))
        diff=(abs(Y[idx,:B]-y['split'][idx,:B])-abs(Y[idx,:B]-y['native'][idx,:B])).mean(1)
        seg=np.bincount(inv,weights=diff)/n
        j=np.random.default_rng(4601).choice(len(keys),(5000,len(keys)),replace=True)
        ci=np.percentile(seg[j].mean(1),[2.5,97.5])
        row=outcomes[scope]['split_vs']['native']
        gap=max(gap,abs(ci[0]-row['low']),abs(ci[1]-row['high']))
    assert gap<1.e-10
    size={}
    for name,feature in nets.items():
        # Remove the shared terminal value, already a linear combination of the last 16 observations.
        raw=feature+q[:,-8:].mean(1)[:,None]
        size[name]=dict(raw_rms=np.sqrt(np.mean(raw**2)),feature_rms=np.sqrt(np.mean(feature**2)),
                         delta_common=np.mean(abs(y[name]-y['common'])))
    for s in ('42','123','789'):
        for other in ('42','123','789'):
            if s!=other:assert not np.array_equal(nets['split'+s],nets['split'+other])
    safe_save('audit.json',dict(match_tables=3,qr_max=err,summary_max=gap,head=size))


if __name__=='__main__':
    assert __debug__ and out.resolve()==Path.cwd()/out
    main()

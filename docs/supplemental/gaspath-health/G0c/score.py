"""Frozen group splits, common physical correction and group-level paired intervals."""
import json,os
from physics import compare
from common import *


def fit(h,y,train,g):
    # Solve with training-group weights summing to one. The intercept is unpenalised.
    a=np.flatnonzero(train)
    _,rev,n=np.unique(g[a],return_inverse=True,return_counts=True)
    w=1/n[rev]/len(n)
    x=h[a]
    mu=w@x
    sd=np.sqrt(w@((x-mu)**2)).clip(1e-8)
    x=(x-mu)/sd
    H=x.T*w
    y0=w@y[a]
    beta=np.linalg.solve(H@x+.0053*np.eye(x.shape[1]),H@(y[a]-y0))
    return ((h-mu)/sd)@beta+y0


def inputs():
    x,g,f,active,c=archive()
    Y=blocks(x[:,320:,3]-x[:,312:320,3].mean(1,keepdims=True))
    q,z=historian(x[:,:320])
    b=blocks(q)
    h=np.column_stack([q[:,-16:],b,np.einsum('bi,bij->bj',b,z)])
    assert h.shape==(len(g),38)
    A=design(x,c)
    nets={}
    for j,s in enumerate([0,42,123,789]):
        idx=str(s) if j else ''
        with np.load(out/f'b{j}.npz') as data:
            assert data['tag']==s and np.array_equal(g,data['g']) and np.array_equal(f,data['f'])
            assert json.loads((out/f'control{j}.json').read_text())['tag']==s
            nets['native'+idx],nets['split'+idx]=data['pred'][:2]
            if not j:nets['shift']=data['pred'][2]
    return g,f,active,Y,A,q,h,nets


def assess(loss,g,f,z):
    keys=np.unique(g[z])
    groupfolds=np.array([f[g==k][0] for k in keys])
    a={m:np.array([l[(g==k)&z].mean() for k in keys]) for m,l in loss.items()}
    rows={}
    for m in list(a):
        if m!='split':
            rows[m]=compare(a[m],a['split'],keys,groupfolds)
    obj=dict(windows=int(z.sum()),segments=len(keys),MAE={k:v.mean() for k,v in a.items()},
             split_vs=rows)
    # Interaction in degrees C. Negative indicates a larger reduction in pretrained.
    d1=a['split']-a['native']
    obj['random_effects']={}
    for suffix in ['42','123','789','_meanerr','_ensemble']:
        d2=a['split'+suffix]-a['native'+suffix]
        w=d1-d2
        ix=np.random.default_rng(4601).integers(len(keys),size=(5000,len(keys)))
        obj['random_effects'][suffix]=dict(random_delta=d2.mean(),interaction=w.mean(),
              ci=np.quantile(w[ix].mean(1),[.025,.975]).tolist())
    return obj


def main():
    assert not (out/'outcomes.json').exists()
    g,f,active,Y,A,q,h,nets=inputs()
    scores={m:np.full_like(Y,np.nan) for m in ['physical','common','linear',*nets]}
    for k in range(4):
        tr=f!=k
        te=~tr
        assert not set(g[tr])&set(g[te])
        base=np.column_stack([fit(A[:,j],Y[:,j],tr,g) for j in range(30)])
        resid=Y-base
        scores['physical'][te]=base[te]
        scores['common'][te]=base[te]+fit(h,resid,tr,g)[te]
        scores['linear'][te]=base[te]+fit(np.c_[h,q],resid,tr,g)[te]
        for m,net in nets.items():
            for j in range(30):
                scores[m][te,j]=base[te,j]+fit(np.c_[h,net[:,j]],resid[:,j],tr,g)[te]
        print('scored fold',k,flush=True)
    for u in scores.values():assert np.isfinite(u).all()
    for m in ['native','split']:
        scores[m+'_ensemble']=np.stack([scores[m+str(s)] for s in (42,123,789)]).mean(0)
    # Private audit material, no absolute chronology or site identifiers in public reports.
    tmp=Path(os.environ['GASPATH_SCRATCH'])/'predictions.npz'
    np.savez(tmp,**scores)
    os.link(tmp,out/tmp.name)
    ans={}
    for scope,z,j in [('first96',np.ones(len(g),bool),6),('active480',active,30),
                      ('all480',np.ones(len(g),bool),30)]:
        losses={m:abs(Y[:,:j]-u[:,:j]).mean(1) for m,u in scores.items()}
        for m in ['native','split']:
            losses[m+'_meanerr']=np.stack([losses[m+str(s)] for s in (42,123,789)]).mean(0)
        data=assess(losses,g,f,z)
        for name,v in [('feature',nets),('prediction',scores)]:
            a,b=[v[m][z,:j].ravel() for m in ('native','split')]
            data[name]=dict(abs_gap=abs(a-b).mean(),corr=np.corrcoef(a,b)[0,1])
        ans[scope]=data
    save=True
    for scope in ['first96','active480']:
        vs=ans[scope]['split_vs']
        for name in ['physical','common','linear','native','shift','split_meanerr','split_ensemble']:
            save=save and vs[name]['gain']>=.03 and vs[name]['high']<0
        save=save and vs['native']['folds']>=3 and all(vs['split'+s]['gain']>0 for s in ['42','123','789'])
    ans['proceed']=bool(save)
    safe_save('outcomes.json',ans)


if __name__=='__main__':
    assert __debug__ and out.resolve()==Path.cwd()/out
    main()

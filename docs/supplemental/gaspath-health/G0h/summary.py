"""Aggregate only after all four branches have sealed predictions."""
from encode import D,R,np,s,guard,TMP,os
from prepare import init
from estimate import source
import json
names=('original','control','added')
def main():
    lock=guard('summary')
    assert not (R/'report.json').exists()
    a=init()
    au={}
    preds=[]
    c=None
    for j,model in enumerate(s.changed):
        with np.load(R/f'pred{j}.npz') as f:
            assert str(f['source'])==source(j) and str(f['model'])==model
            assert np.array_equal(f['g'],a['g']) and np.array_equal(f['fold'],a['fold'])
            if c is None:c=f['coverage']
            assert np.array_equal(c,f['coverage'])
            pred=f['prediction']
            assert pred.shape==(8719,30,5) and np.isfinite(pred).all()
            preds.append(pred)
            stat=f['stat']
            with np.load(R/f'net{j}.npz') as z:err=float(z['replay'])
            au[model]=dict(driver=float(f['gap']),replay=err,cpu=float(f['cpu']),
              ratio=np.quantile(stat[:,:,0],[0,.25,.5,.75,1]).tolist(),rank=[int(stat[:,:,1].min()),int(stat[:,:,1].max())],
              projection=stat[:,:,2].max().item(),dropped=int(stat[:,:,3].sum()))
    audit=0.
    def assess(mask,b):
        nonlocal audit
        ids=a['g'][mask]
        seg=np.unique(ids)
        folds=np.array([a['fold'][a['g']==j][0] for j in seg])
        assert set(folds)==set(range(4))
        draws=np.random.default_rng(4601).integers(len(seg),size=(5000,len(seg)))
        def pooled(x):
            u=x[mask,:b].mean(1)
            z=np.array([u[ids==j].mean(0) for j in seg])
            nonlocal audit
            audit=max(audit,float(np.max(abs(z.mean(0)-np.tensordot(s.old.weights(ids),u,axes=1)))))
            return z
        def compare(x,y):
            nonlocal audit
            delta=x-y
            ci=np.quantile(delta[draws].mean(1),[.025,.975])
            w=np.stack([np.bincount(d,minlength=len(seg))/len(seg) for d in draws])
            audit=max(audit,float(abs(ci-np.percentile(w@delta,[2.5,97.5])).max()))
            byfold=np.array([delta[folds==j].mean() for j in range(4)])
            return dict(delta=delta.mean(),ci=ci.tolist(),folds=byfold.tolist(),
                        improve=int((byfold<0).sum()),wins=int((delta<0).sum()))
        hit=pooled(c)
        cover=np.array([hit[folds==k].mean() for k in range(4)])
        rows=dict(segments=len(seg),windows=len(ids),coverage=hit.mean(),fold_coverage=cover.tolist(),
                  support=bool(hit.mean()>=.5 and (cover>=.5).sum()>=3),models={})
        T=[];A=[]
        for j,model in enumerate(s.changed):
            allerr=pooled(abs(a['y'][:,:,[0,1,2,2,2]]-preds[j]))
            v=allerr[:,2:]
            total=(allerr[:,0:1]/20+allerr[:,1:2]/5+v)/3
            rec={'speed':allerr[:,0].mean(),'pressure':allerr[:,1].mean()}
            for key,err in [('temperature',v),('joint',total)]:
                table={name:err[:,k].mean() for k,name in enumerate(names)}
                for col,against in enumerate(names[:2]):
                    table['vs_'+against]=dict(**compare(err[:,2],err[:,col]),reduction=1-err[:,2].mean()/err[:,col].mean())
                rec[key]=table
            rows['models'][model]=rec
            T.append(v[:,2]-v[:,1]);A.append(v[:,2])
        rows['interaction']={m:compare(T[0],T[j]) for j,m in enumerate(s.changed) if j}
        rows['interaction']['average']=compare(T[0],np.mean(T[1:],axis=0))
        rows['pre_vs_random_after']=compare(A[0],np.mean(A[1:],axis=0))
        return rows
    full=assess(np.ones(len(c),bool),6)
    strong=assess(a['active'],30)
    v=strong['models'][s.changed[0]]['temperature']
    z=full['models'][s.changed[0]]['temperature']
    d=v['vs_control']
    h=strong['interaction']
    decision=dict(coverage=strong['support'],gain=bool(d['reduction']>=.03),interval=bool(d['ci'][1]<0),
                  fold=d['improve']>=3,original=bool(v['added']<=v['original']),
                  safety=bool(z['added']<=min(z['original'],z['control'])),
                  specific=bool(h['average']['ci'][1]<0 and all(h[m]['delta']<0 for m in s.changed[1:])))
    assert audit<1.e-8
    results=dict(first96=full,active480=strong,checks=au,check_max=audit,criteria=decision,advance=all(decision.values()))
    p=TMP/'report.json'
    p.write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    os.link(p,R/'report.json')
    print(decision,'advance',results['advance'])
if __name__=='__main__':main()

"""Paired, equal-segment scoring of the sealed predictions."""
import numpy as np,csv,json
from test import R,D,signature
def write(name,records):
    with (D/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
        w.writeheader();w.writerows(records)
def by(x,g):return np.array([x[g==i].mean() for i in np.unique(g)])
def compare(x,y,g,fold):
    a=by(abs(x),g);b=by(abs(y),g)
    d=a-b
    i=np.random.default_rng(4601).integers(len(d),size=(5000,len(d)))
    lo,hi=np.quantile(d[i].mean(1),[.025,.975])
    return dict(ref=a.mean(),aug=b.mean(),gain=d.mean(),lo=lo,hi=hi,percent=100*d.mean()/a.mean(),better=int((d>0).sum()),
        **{'fold'+str(k):by(abs(x[fold==k])-abs(y[fold==k]),g[fold==k]).mean() for k in range(4)})
def passes(a):return bool(a['percent']>=3 and a['lo']>0 and all(a['fold'+str(k)]>0 for k in range(4)))
def center(z,g):
    _,ix=np.unique(g,return_inverse=True)
    return z-by(z,g)[ix,None]
if __name__=='__main__':
    a=np.load('runs/s46_codex/episodes.npz'); fit=a['p']==0
    act=a['active'][fit];g=a['g'][fit];f=a['folds'][fit]
    v=np.load(R/'sample.npz');o=v['h']
    methods=('oilR','changeR','changeT','levelR','levelT')
    slopes={key:[] for key in methods}
    r={key+tail:np.full((len(g),30),np.nan) for key in methods for tail in ('','H')}
    stamp=signature();checks=[];aff=np.full(len(g),np.nan)
    for k in range(4):
        with np.load(R/f'out{k}.npz') as out:
            i=out['te']
            assert str(out['sig'])==stamp and np.array_equal(i,np.flatnonzero(f==k))
            checks.append(out['meta'].tolist())
            aff[i]=out['rlinear']
            for name in r:r[name][i]=out[name]
            for key in methods:slopes[key].append(float(np.median(out['beta'+key+'H'][:,86])))
    assert all(np.isfinite(z).all() for z in r.values()) and np.isfinite(aff).all()
    m=o[:,1,4];h=o[:,1,2:4];heat=h.mean(1)-o[:,1,:2].mean(1)
    carry=v['ret']-m[:,None]
    audit=dict(folds=checks,fields_max_error=v['gaps'].tolist(),
         affine_max=float(abs(aff).max()),affine_mae=by(abs(aff),g).mean(),
         supply_abs_diff=by(abs(o[:,1,0]-o[:,1,1]),g).mean(),
         total_between=int(((h.min(1)<=m)&(m<=h.max(1))).sum()),positive=int((heat>0).sum()),
         H_between_segment_sd=by(heat,g).std(),H_within_segment_rms=np.sqrt(by(center(heat[:,None],g)**2,g).mean()),
         H_medians=slopes,distinct=len(m))
    rows=[];extra=[];diff=[];pred={}
    for scope,mask in [('all',np.ones(len(g),bool)),('active',act)]:
        u=g[mask];w=f[mask]
        ids=np.unique(u);header=dict(scope=scope,n=int(mask.sum()),groups=len(ids))
        for name in methods:
            x,y=[r[name+t][mask] for t in ('','H')]
            stat=dict(**header,method=name,**compare(x,y,u,w))
            rows.append(stat);pred[name,scope]=stat
            for test,a1,b1 in [('signed_mean_abs',x.mean(1),y.mean(1)),('segment_centered',center(x,u),center(y,u))]:
                extra.append(dict(**header,method=name,target=test,**compare(a1,b1,u,w)))
        extra.append(dict(**header,method='oilR',target='persistence_vs_aug',**compare(carry[mask],r['oilRH'][mask],u,w)))
        for key in ('change','level'):
            da,db=[by(abs(r[key+net][mask])-abs(r[key+net+'H'][mask]),u) for net in ('T','R')]
            di=da-db
            j=np.random.default_rng(4601).integers(len(ids),size=(5000,len(ids)))
            lo,hi=np.quantile(di[j].mean(1),[.025,.975])
            diff.append(dict(**header,measure=key,Tgain=da.mean(),Rgain=db.mean(),net=di.mean(),lo=lo,hi=hi))
    test=dict(witness=passes(pred['oilR','all']),positive=all(k>0 for k in slopes['oilR']),
              not_exact=bool(audit['affine_max']>.001))
    for net in ('R','T'):
        key='change'+net
        test[key]=passes(pred[key,'active'])
        test[key+'_all']=bool(pred[key,'all']['gain']>=0)
    audit.update(components=test,passed=all(test.values()))
    write('effects',rows);write('decomposition',extra);write('interaction',diff)
    (D/'audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n')
    print('decision',test,audit['passed'])

"""G0f. Training-fold residualization of one working-point rate sensitivity."""
from pathlib import Path
import sys,os,json,fcntl
import numpy as np
import torch
from scipy.linalg import lstsq
sys.path.extend(['reports/g0c','reports/g0d','reports/g0e'])
from common import archive,design,historian,blocks,validate
from physics import compare
from score import fit
from operator_d import kernels
from tangent import scan

out=Path('runs/g0f')
scratch=Path(os.environ.get('GASPATH_SCRATCH','.'))


def thermal(x):
    # S46 stored power relative to the last eight historical samples.
    p=x[:,320:,0]/60.
    e=np.ones((len(x),30,1))
    state=scan(p,e)[:,:,0,:]
    sq=p*p
    return np.stack((blocks(state[:,:,0]),blocks(sq),blocks(scan(sq,e)[:,:,0,0]),blocks(state[:,:,1])),2)


def components(x,c):
    h=x[:,:320]
    q,z=historian(h)
    b=blocks(q)
    history=np.column_stack([q[:,-16:],b,np.einsum('bi,bij->bj',b,z)])
    D=design(x,c)
    scalar=kernels(torch.from_numpy(x[:,:,0]))[2].numpy()
    return history,D,scalar,thermal(x)


def checks(x,c):
    a=validate(x,c)
    t=x[::523].copy()
    ctx=c[::523]
    frozen=components(t,ctx)
    mod=t.copy()
    mod[:,320:,1:]+=1.e5
    assert all(np.array_equal(u,w) for u,w in zip(frozen,components(mod,ctx)))
    for j in range(1,31):
        mod=t.copy()
        mod[:,320+j*16:,0]+=600.
        altered=components(mod,ctx)
        for u,w in zip(frozen[1:],altered[1:]):assert np.array_equal(u[:,:j],w[:,:j])
    p=t[:,320:,0]/60
    e=np.ones((len(p),30,1))
    h=1e-5
    fd=blocks((scan(p,e,h)[:,:,0,0]-scan(p,e,-h)[:,:,0,0])/(2*h))
    a['central']=float(np.max(abs(fd-frozen[-1][:,:,-1])/(1+abs(fd))))
    assert a['central']<1.e-6
    a.update(future=0,observed_temperature=0,origin=float(abs(x[:,312:320,0].mean(1)).max()),
             orthogonal=0,qr=0,replay_head=0,replay_shared=0,replay_physical=0)
    return a


def partial(X,v,tr,w):
    mean=w@X[tr]
    sd=np.sqrt(w@((X[tr]-mean)**2)).clip(1.e-8)
    A=np.column_stack([np.ones(len(X)),(X-mean)/sd])
    coeff,_,rank,_=lstsq(A[tr]*np.sqrt(w[:,None]),v[tr]*np.sqrt(w),cond=1e-10,lapack_driver='gelsd')
    u=v-A@coeff
    raw=np.sqrt(w@((v[tr]-w@v[tr])**2))
    rem=np.sqrt(w@((u[tr]-w@u[tr])**2))
    ratio=rem/raw if raw else 0.
    zero=raw<1e-10 or ratio<1e-8
    if zero:u[:]=0.
    defect=np.max(abs(A[tr].T@(w*u[tr])))/max(raw,1.e-10)
    assert defect<1.e-7,defect
    return u,[raw,rem,ratio,rank,float(zero)],defect


def predict(x,g,f,c,y,proof):
    hist,D,s,F=components(x,c)
    assert F.shape==(8719,30,4) and hist.shape[1]==38
    def aligned(file,label,keys):
        with np.load(file) as z:
            assert np.array_equal(z['g'],g) and np.array_equal(z[label],f)
            return [z[k] for k in keys]
    power,shared=aligned('runs/g0d/pred0.npz','fold',['physical','shared'])
    head,=aligned('runs/g0e/heads.npz','fold',['head'])
    z,=aligned('runs/g0c/b0.npz','f',['pred'])
    old=z[0]
    ans=dict(head=head,shared=shared)
    variants=['with_head','no_head']
    stats={name:[] for name in variants}
    for name in variants:
        for col in ['base','plus','innovation']:ans[name+'_'+col]=np.full_like(y,np.nan)
    covered=np.zeros(len(g),int)
    for k in range(4):
        te=f==k
        tr=~te
        covered[te]+=1
        assert not set(g[te])&set(g[tr])
        _,inv,n=np.unique(g[tr],return_inverse=True,return_counts=True)
        w=1./n[inv]/len(n)
        for j in range(30):
            p=fit(D[:,j],y[:,j],tr,g)
            r=y[:,j]-p
            X=np.column_stack([hist,D[:,j],s[:,j]])
            assert X.shape[1]==55
            proof['replay_physical']=max(proof['replay_physical'],abs(power[te,j]-p[te]).max())
            for name in variants:
                A=np.column_stack([X,old[:,j]]) if name=='with_head' else X
                legacy,field=(head,'replay_head') if name=='with_head' else (shared,'replay_shared')
                # Audit of archived predictions, never used to fit another fold.
                original=p+fit(A,r,tr,g)
                proof[field]=max(proof[field],abs(legacy[te,j]-original[te]).max())
                B=np.column_stack([A,F[:,j,:3]])
                u,record,defect=partial(B,F[:,j,3],tr,w)
                proof['orthogonal']=max(proof['orthogonal'],defect)
                base=p+fit(B,r,tr,g)
                plus=p+fit(np.c_[B,u],r,tr,g)
                # Independent scalar identity for a training-orthogonal ridge update.
                centered=u-(w@u[tr])
                variance=w@centered[tr]**2
                scale=max(np.sqrt(variance),1.e-8)
                slope=(w*centered[tr])@(y[tr,j]-base[tr])/(variance+.0053*scale**2)
                err=abs(plus[te]-base[te]-centered[te]*slope).max()
                proof['qr']=max(proof['qr'],err)
                stats[name].append(record+[k,j,slope])
                for key,v in [('base',base),('plus',plus),('innovation',u)]:ans[name+'_'+key][te,j]=v[te]
        print('fold',k,'max projection defect',proof['orthogonal'],'max update check',proof['qr'],flush=True)
    assert np.all(covered==1) and all(np.isfinite(v).all() for v in ans.values())
    assert max(proof[k] for k in ['replay_shared','replay_head','replay_physical','qr'])<1.e-7
    return ans,{key:np.array(val) for key,val in stats.items()},F[:,:,3]


def evaluate(Y,g,f,active,ans,stats,v):
    results={}
    for tag,z,j in [('first96',np.ones(len(g),bool),6),('active480',active,30),('all480',np.ones(len(g),bool),30)]:
        keys=np.unique(g[z])
        folds=np.array([f[g==i][0] for i in keys])
        def mean(u):return np.array([u[z&(g==k),:j].mean() for k in keys])
        a={name:mean(abs(Y-pred)) for name,pred in ans.items() if 'innovation' not in name}
        row={'windows':int(z.sum()),'segments':len(keys),'mae':{n:m.mean() for n,m in a.items()}}
        for name in stats:
            b=name+'_base'
            p=name+'_plus'
            step=ans[p]-ans[b]
            harm=(Y-ans[b])*step<0
            v0=mean(v**2).mean()
            u0=mean(ans[name+'_innovation']**2).mean()
            delta=a[p]-a[b]
            coll=stats[name]
            c=coll[coll[:,6]<j]
            ctr=compare(a[b],a[p],keys,folds)
            row[name]=dict(contrast=ctr,vs_head=compare(a['head'],a[p],keys,folds),
                vs_shared=compare(a['shared'],a[p],keys,folds),fold_delta=[delta[folds==k].mean() for k in range(4)],
                raw_rms=np.sqrt(v0),innovation_rms=np.sqrt(u0),held_ratio=np.sqrt(u0/v0),
                train_ratio=np.quantile(c[:,2],[0,.25,.5,.75,1]),skipped=int(c[:,4].sum()),
                wrong_loss=mean(abs(step)*harm).mean(),effective_change=mean(np.minimum(abs(Y-ans[p])-abs(Y-ans[b]),0)).mean(),
                abs_change=mean(abs(step)).mean(),favorable=bool(ctr['gain']>=.03 and ctr['high']<0 and ctr['folds']>=3))
        if tag!='active480':
            assert np.isfinite(row['mae']['head'])
        row['pass_scope']=bool(row['with_head']['favorable'] and
                      row['mae']['with_head_plus']<=min(row['mae']['head'],row['mae']['shared']))
        results[tag]=row
    results['proceed']=all(results[n]['pass_scope'] for n in ('first96','active480'))
    return results


if __name__=='__main__':
    assert __debug__ and out.resolve()==Path.cwd()/out
    guard=(out/'scalar.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (out/'oof.npz').exists() and not (out/'report.json').exists()
    x,g,f,active,c=archive()
    Y=blocks(x[:,320:,3]-x[:,312:320,3].mean(1,keepdims=True))
    audit=checks(x,c)
    nets,info,v=predict(x,g,f,c,Y,audit)
    res=evaluate(Y,g,f,active,nets,info,v)
    res['audit']=audit
    for k in info:res['audit'][k+'_rank_range']=[int(info[k][:,3].min()),int(info[k][:,3].max())]
    np.savez(scratch/'oof.npz',**nets,**info,g=g,fold=f,v=v)
    (scratch/'report.json').write_text(json.dumps(res,indent=2,allow_nan=False,default=lambda z:z.tolist())+'\n')
    for fname in ['oof.npz','report.json']:os.link(scratch/fname,out/fname)
    print('verified. proceed',res['proceed'])
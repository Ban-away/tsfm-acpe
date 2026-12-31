"""Paired identity for archived block predictions. No raw series exported."""
from readout import inputs,out,old,save,read,seeds
import numpy as np
import fcntl

def summ(v,W):
    return [float(v.mean()),*np.quantile(W@v,[.025,.975]).tolist()]


def masks(r,c):
    a,b=np.abs(r),np.abs(c)
    same=r*c>0
    good=same&(b<2*a)
    wrong=r*c<0
    big=same&(b>2*a)
    zero=(a==0)&(b>0)
    tie=~(wrong|big|good|zero)
    assert np.array_equal((wrong.astype(int)+big+good+zero+tie),np.ones_like(r))
    direct=good&(b<=a)
    cross=good&(b>a)
    losses={'wrong':(wrong,b),'harmful_cross':(big,b-2*a),
            'effective':(good,-np.minimum(b,2*a-b)),
            'unneeded':(zero,b),'tie':(tie,np.zeros_like(b)),
            'effective_direct':(direct,-b),'effective_cross':(cross,b-2*a),
            'all_cross':(same&(b>a),b-2*a)}
    d=abs(r-c)-abs(r)
    assert np.array_equal(good,d<0) and np.array_equal(wrong|big|zero,d>0)
    return losses


def decompose(y,base,p,group,W):
    r=y-base
    c=p-base
    parts=masks(r,c)
    data={}
    total=np.zeros(len(W[0]))
    vals={}
    for name,(mask,val) in parts.items():
        frac=group(mask)
        v=group(mask*val)
        vals[name]=v
        if name not in ('effective_direct','effective_cross','all_cross'):total+=v
        data[name]=dict(rate=summ(frac,W),contrib=summ(v,W),blocks=int(mask.sum()))
    check=group(abs(y-p))-group(abs(y-base))
    error=float(abs(check-total).max())
    assert error<1.e-10
    assert np.max(abs(vals['effective_direct']+vals['effective_cross']-vals['effective']))<1e-10
    increase=vals['wrong']+vals['harmful_cross']+vals['unneeded']
    for nm in ('wrong','harmful_cross'):
        den=W@increase
        if np.min(den)>0:
            data[nm]['share']=[vals[nm].mean()/increase.mean(),*np.quantile((W@vals[nm])/den,[.025,.975])]
    data.update(wrong_minus_cross=summ(vals['wrong']-vals['harmful_cross'],W),
                added=summ(increase,W),net=summ(check,W),abs_step=summ(group(abs(c)),W),
                reconstruction_error=error)
    return data


def groups(g):
    keys,idx,n=np.unique(g,return_inverse=True,return_counts=True)
    def mean(a):
        return np.bincount(idx,weights=a.astype(float),minlength=len(n))/n
    ix=np.random.default_rng(4601).integers(len(keys),size=(5000,len(keys)))
    W=np.array([np.bincount(row,minlength=len(keys)) for row in ix])/len(keys)
    return keys,mean,W


def scope(x,g,f,y,nets,mask,j,scope_name,original):
    gs=g[mask]
    keys,G,W=groups(np.repeat(gs,j))
    folds=np.array([f[g==s][0] for s in keys])
    assert np.array_equal(np.unique(folds),np.arange(4))
    a={nm:pred[mask,:j].ravel() for nm,pred in nets.items()}
    Y=y[mask,:j].ravel()
    loss={nm:G(abs(Y-pred)) for nm,pred in a.items()}
    basic=['native','ordered','head']
    for typ in basic:
        loss[typ+'_meanerr']=np.mean([loss[typ+str(i)] for i in seeds[1:]],0)
    for key,v in original[scope_name]['MAE'].items():
        assert abs(loss[key].mean()-v)<1e-10,key
    decom={}
    for typ in basic:
        for suffix in ('','42','123','789'):
            nm=typ+suffix
            decom[nm]=decompose(Y,a['shared'],a[nm],G,W)
    decom['order_change']=decompose(Y,a['native'],a['ordered'],G,W)
    decom['readout_change']=decompose(Y,a['native'],a['head'],G,W)
    def comparison(val,ref):
        delta=val-ref
        return dict(delta=summ(delta,W),gain=float(1-val.mean()/ref.mean()),
                    folds=sum(delta[folds==k].mean()<0 for k in range(4)),wins=(delta<0).sum())
    refs=['shared','history','physical','head_ensemble','head_meanerr']
    vs={nm:comparison(loss['head'],loss[nm]) for nm in refs+['native','head42','head123','head789']}
    a1=loss['head']-loss['native']
    a2=loss['head_meanerr']-loss['native_meanerr']
    diff=summ(a1-a2,W)
    def passes(n):
        return bool(vs[n]['gain']>=.03 and vs[n]['delta'][2]<0)
    tests=dict(readout=bool(passes('native') and vs['native']['folds']>=3),
               interaction=bool(diff[2]<0),
               stronger_test=bool(all(passes(n) for n in refs) and vs['shared']['folds']>=3
                                 and all(vs['head'+str(i)]['gain']>0 for i in seeds[1:])))
    return dict(groups=len(keys),windows=len(gs),blocks=len(Y),mae={nm:v.mean() for nm,v in loss.items()},
                head_vs=vs,random_change=summ(a2,W),interaction=diff,decomp=decom,tests=tests)


def direction(x,g,active,y,nets):
    # End eight seconds vs eight seconds immediately preceding the block, with no look-ahead.
    p=x[active,:,0]
    sign=np.sign(p[:,320:].reshape(-1,30,16)[:,:,8:].mean(2)
                -p[:,312:792].reshape(-1,30,16)[:,:,:8].mean(2)).ravel()
    gs=np.repeat(g[active],30)
    keys=np.intersect1d(gs[sign>0],gs[sign<0])
    assert len(keys)>0
    where=np.isin(gs,keys)
    desc=dict(common_segments=len(keys),excluded_blocks=int((~where).sum()))
    for code,name in [(1,'up'),(-1,'down'),(0,'flat')]:
        sel=where&(sign==code)
        d=desc[name]=dict(blocks=int(sel.sum()),segments=len(np.unique(gs[sel])))
        if d['segments']<3:continue
        _,G,W=groups(gs[sel])
        Y=y[active].ravel()[sel]
        a={nm:nets[nm][active].ravel()[sel] for nm in ['native','ordered','head','shared']}
        d['mae']={nm:G(abs(Y-pred)).mean() for nm,pred in a.items()}
        for nm in ['ordered','native','head']:
            d[nm]=decompose(Y,a['shared'],a[nm],G,W)
    assert sum(desc[k]['blocks'] for k in ['up','down','flat'])+desc['excluded_blocks']==len(gs)
    return desc


def run():
    assert __debug__ and not (out/'parts.json').exists()
    lock=(out/'decompose.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    x,g,f,active,c,Y,nets=inputs()
    with np.load(out/'heads.npz') as d:
        assert np.array_equal(d['g'],g) and np.array_equal(d['fold'],f)
        for nm in ['head','head42','head123','head789']:
            nets[nm]=d[nm]
            assert nets[nm].shape==Y.shape and np.isfinite(nets[nm]).all()
    for method in ['native','ordered','head']:
        nets[method+'_ensemble']=np.mean([nets[method+str(i)] for i in seeds[1:]],axis=0)
    allz=np.ones(len(g),bool)
    ori=read(old/'outcomes.json')
    summary={}
    for nm,z,j in [('first96',allz,6),('active480',active,30),('all480',allz,30)]:
        summary[nm]=scope(x,g,f,Y,nets,z,j,nm,ori)
    primary=[summary[n] for n in ['first96','active480']]
    summary['gates']={k:all(v['tests'][k] for v in primary) for k in primary[0]['tests']}
    w=[v['decomp']['ordered']['wrong_minus_cross'] for v in primary]
    summary['dominant']='wrong' if min(a[1] for a in w)>0 else ('harmful_cross' if max(a[2] for a in w)<0 else 'uncertain')
    summary['power_direction']=direction(x,g,active,Y,nets)
    save('parts.json',summary)
    print(summary['gates'],summary['dominant'])


if __name__=='__main__':run()

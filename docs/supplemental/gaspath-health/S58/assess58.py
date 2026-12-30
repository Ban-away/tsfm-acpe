from score58 import *
from functools import lru_cache

@lru_cache(None)
def draws(n):return np.random.default_rng(4601).integers(n,size=(5000,n))
def paired(d):
    n=len(d);rep=q.boot(n)@d
    chk=d[draws(n)].mean(1)
    assert abs(rep-chk).max()<1e-11
    return np.quantile(rep,[.025,.975],axis=0)
def marks(z,b):
    # Independent algebra for fixed reference and response-independent offsets.
    L=b[4:7]
    flag=(abs(z)>L).any(1)
    return np.column_stack([flag]+[(~flag[:,None])*(0.5*(L-z<amp*f)+0.5*(L+z<amp*f)) for f in (1,481/960)])
def review():
    src=start(True);check_partition()
    C=sealed();orig=q.sealed()
    models=names+ens+means+mods+ensembles+tuple(f+'_mean' for f in fam)
    assert len(set(models))==46
    ref=csv(s.D,'effects').set_index(['clock','condition','control'])
    prev=csv(r55.D,'metrics').set_index(['clock','subset','model'])
    pairs=[];alerts=[];replay=[];inter=[];mag=[];transfer=[];summary=[]
    for part in ('fit','cal'):
        ii=s.fitted_data()['fit'] if part=='fit' else calix(old.sample('original'))
        for m in changed:transfer.append([part,m,*read(part,m,ii)[1]])
    for tag in tags:
        i,a,y,(g,p,active),err=q.data(tag)
        w0=p==2;w1=w0&active
        masks={'all':w0,'active':w1}
        checks=[0.]*4
        stats={}
        def add(m,r,b):
            z=r.mean(1)
            u=q.mark(r,b)[:,:7]
            assert np.array_equal(u,marks(z,b))
            e=(abs(r)/amp).mean(2)
            v=np.column_stack([(abs(z)/amp).mean(1),e[:,:6].mean(1),e.mean(1),u,abs(z)])
            for sub,w in masks.items():
                stats[sub,m]=old.by(v[w],g[w])
                if m in (T,I):
                    fixed=q.mark(r,orig[pre])[:,:7]
                    assert np.array_equal(fixed,marks(z,orig[pre]))
                    stats[sub,m+'_fixed']=old.by(fixed[w],g[w])
        with np.load(R/(tag+'.npz')) as f:
            assert str(f['src'])==q.sig() and all(np.array_equal(f[k],v) for k,v in zip(('i','g','phase','active'),(i,g,p,active)))
            for m,r in q.predictions(tag,src,i,a,y):
                checks[0]=max(checks[0],abs(r.mean(1)-f[m]).max())
                add(m,r,orig[m])
                if m==base:r0=r
        for m in changed:transfer.append([tag,m,*read(tag,m,i)[1]])
        corr=corrections(tag,i,a['h'],src)
        for m,bias in corr.items():
            rr=r0-bias[:,None,:]
            checks[1]=max(checks[1],abs(rr.mean(1)-r0.mean(1)+bias).max(),abs(np.diff(rr,axis=1)-np.diff(r0,axis=1)).max())
            add(m,rr,C[m])
        for sub,w in masks.items():
            n=len(np.unique(g[w]))
            meta=[tag,sub,int(w.sum()),n]
            for f in families+fam:
                stats[sub,f+'_mean']=np.mean([stats[sub,f+str(k)] for k in seeds],axis=0)
            for k,x in [('T',corr[T]),('I_T',corr[I]-corr[T]),('I',corr[I])]:
                mag.append([*meta,k,*old.by(abs(x[w]),g[w]).mean(0)])
            for m in models:
                v=stats[sub,m].mean(0)
                summary.append([*meta,m,*v])
                if m in names+ens+means:
                    checks[3]=max(checks[3],abs(v[3:10]-prev.loc[(tag,sub,m),list(measures)].to_numpy(float)).max())
                    if m!=pre:
                        for col,cond in [(2,sub+'480')]+([(1,'first96')] if sub=='all' else []):
                            z=ref.loc[(tag,cond,m)]
                            checks[2]=max(checks[2],abs(v[col]-z.baseline),abs(stats[sub,pre][:,col].mean()-z.pretrained))
            for cand in (T,I):
                X=stats[sub,cand]
                for m in models:
                    if m==cand:continue
                    Y=stats[sub,m]
                    d=X[:,:10]-Y[:,:10]
                    ci=paired(d)
                    for j,k in enumerate(('mean480','first96','block480')):
                        if sub=='active' and j==1:continue
                        pairs.append([*meta,cand,m,k,X[:,j].mean(),Y[:,j].mean(),1-X[:,j].mean()/Y[:,j].mean(),d[:,j].mean(),*ci[:,j]])
                    for j,k in enumerate(measures,3):
                        alerts.append([*meta,cand,m,k,X[:,j].mean(),Y[:,j].mean(),d[:,j].mean(),*ci[:,j]])
                V=stats[sub,cand+'_fixed'];W=stats[sub,pre][:,3:10]
                d=V-W;ci=paired(d)
                for j,k in enumerate(measures):
                    alerts.append([*meta,cand,'fixed_T54',k,V[:,j].mean(),W[:,j].mean(),d[:,j].mean(),*ci[:,j]])
            for mode in ('mean','ensemble'):
                d1=stats[sub,I][:,:3]-stats[sub,T][:,:3]
                d2=stats[sub,'sep_rand_'+mode][:,:3]-stats[sub,'add_rand_'+mode][:,:3]
                u=d1-d2;ci=paired(u)
                for j,k in enumerate(('mean480','first96','block480')):
                    if sub=='active' and j==1:continue
                    inter.append([*meta,mode,k,d1[:,j].mean(),d2[:,j].mean(),u[:,j].mean(),*ci[:,j]])
        print('AUDIT',tag,checks,flush=True)
        assert max(checks)<1e-7
        replay.append([tag,err,*checks])
    meta='clock subset windows groups '
    table('response',pairs,meta+'model control metric candidate baseline reduction delta lo hi')
    table('monitor',alerts,meta+'model control metric candidate baseline delta lo hi')
    table('interaction',inter,meta+'mode metric pre_change random_change interaction lo hi')
    table('replay',replay,'clock power residual invariance s54 s55')
    table('magnitude',mag,meta+'term N P T')
    table('metrics',summary,meta+'model mean480 first96 block480 bg N P T rampN rampP rampT absN absP absT')
    table('transfer',transfer,'part model windows gpu replay mean_error N P T')

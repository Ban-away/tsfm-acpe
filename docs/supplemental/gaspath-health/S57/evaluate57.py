from seal57 import *
from functools import lru_cache

@lru_cache(None)
def draws(n):
    return np.random.default_rng(4601).integers(n,size=(5000,n))
def paired(d):
    n=len(d)
    m=q.boot(n)@d
    j=draws(n)
    v=d[j].mean(1)
    assert abs(m-v).max()<1e-12
    return np.quantile(v,[.025,.975],axis=0)
def judge(x,b):
    v=q.mark(x,b)[:,:7]
    z=x.mean(1)
    L=b[4:7]
    bg=(abs(z)>L).any(1)
    z0=np.c_[bg]
    for scale in [1,481/960]:
        z0=np.c_[z0,(~bg[:,None])*(0.5*(L-z<amp*scale)+0.5*(L+z<amp*scale))]
    assert np.array_equal(v,z0)
    return v
def score():
    src=start(True)
    gap=check_partition()
    C=load();prior=q.sealed()
    ref=csv(s.D,'effects').set_index(['clock','condition','control'])
    orig=csv(r55.D,'metrics').set_index(['clock','subset','model'])
    response=[];monitor=[];audit=[];transfer=[];inter=[]
    new='I_'+pre
    for m in changed:transfer.append(['cal',m,*read('cal',m,calix(old.sample('original')))[1]])
    for tag in tags:
        i,a,y,(g,p,active),err=q.data(tag)
        masks={'all':p==2,'active':(p==2)&active}
        E={};V={};avg={'I':0.,'O':0.};checks=[0.]*4
        def record(m,r,b):
            assert r.shape==(len(i),30,3) and np.isfinite(r).all()
            e=(abs(r)/amp).mean(2)
            v=judge(r,b)
            for sub,w in masks.items():
                V[sub,m]=old.by(v[w],g[w])
                E[sub+'480',m]=old.by(e[w].mean(1,keepdims=True),g[w])[:,0]
                if sub=='all':E['first96',m]=old.by(e[w,:6].mean(1,keepdims=True),g[w])[:,0]
                if m==new:V[sub,'fixed']=old.by(judge(r,prior[pre])[w],g[w])
        with np.load(R/(tag+'.npz')) as f:
            assert str(f['src'])==q.sig() and all(np.array_equal(f[k],v) for k,v in zip(('i','g','phase','active'),(i,g,p,active)))
            for m,r in q.predictions(tag,src,i,a,y):
                checks[0]=max(checks[0],abs(r.mean(1)-f[m]).max())
                record(m,r,prior[m])
                if m not in changed:continue
                base=s.fixed_net(tag,i,m)
                dy=delta(tag,m,i,base)
                alt,stats=read(tag,m,i)
                transfer.append([tag,m,*stats])
                for j,k in enumerate(('I','O')):
                    name=k+'_'+m
                    rr=r-dy[j]
                    net=np.array(base,copy=True);net[0]=alt[j]
                    checks[1]=max(checks[1],abs(y-s.apply(a,net,m,s.readfit(m)['beta'])-rr).max())
                    record(name,rr,C[name])
                    if m!=pre:avg[k]=avg[k]+rr/3.
        for k,r in avg.items():record(k+'_ensemble',r,C[k+'_ensemble'])
        models=names+ens+means+tuple(C)+('I_mean','O_mean')
        assert len(set(models))==34
        for cond in ('first96','all480','active480','all','active'):
            resp=cond not in masks
            w=masks['active' if cond.startswith('active') else 'all']
            n=len(np.unique(g[w]));meta=[tag,cond,int(w.sum()),n]
            A=E if resp else V
            for fam in families+('I','O'):
                pref=fam if fam in families else fam+'_rand'
                A[cond,fam+'_mean']=np.mean([A[cond,pref+str(k)] for k in seeds],axis=0)
            if resp:
                for kind in ('mean','ensemble'):
                    left=A[cond,new]-A[cond,pre]
                    right=A[cond,'I_'+kind]-A[cond,'rand_'+kind]
                    d=left-right
                    inter.append([*meta,kind,left.mean(),right.mean(),d.mean(),*paired(d)])
            for m in models+(() if resp else ('fixed_T',)):
                if m==new:continue
                x=A[cond,new if m!='fixed_T' else 'fixed']
                b=A[cond,m if m!='fixed_T' else pre]
                d=x-b;ci=paired(d)
                if resp:
                    response.append([*meta,m,x.mean(),b.mean(),1-x.mean()/b.mean(),d.mean(),*ci])
                    if m in names+ens+means and m!=pre:
                        v=ref.loc[(tag,cond,m)]
                        checks[2]=max(checks[2],abs(v.pretrained-A[cond,pre].mean()),abs(v.baseline-b.mean()))
                else:
                    if m in names+ens+means:
                        checks[3]=max(checks[3],abs(b.mean(0)-orig.loc[(tag,cond,m),list(measures)].to_numpy(float)).max())
                    for j,metric in enumerate(measures):
                        monitor.append([*meta,m,metric,x[:,j].mean(),b[:,j].mean(),d[:,j].mean(),*ci[:,j]])
        print('REPLAY',tag,checks,flush=True)
        assert max(checks)<1e-7
        audit.append([tag,gap,err,*checks])
    meta='clock condition windows groups '
    table('response',response,meta+'control candidate baseline reduction delta lo hi')
    table('monitor',monitor,meta+'control metric candidate baseline delta lo hi')
    table('attribution',inter,meta+'random pre_change random_change interaction lo hi')
    table('audit',audit,'clock gap_seconds power_error residual_error frozen_error S54_error S55_error')
    table('transfer',transfer,'part model windows gpu replay orthogonal rmsN rmsP rmsT weakN weakP weakT IN IP IT ON OP OT')

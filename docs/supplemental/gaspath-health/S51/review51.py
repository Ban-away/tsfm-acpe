"""Recompute matched residuals from the archived G residual and the change in each affine term."""
from common51 import *
from fit46 import pieces,blockcols
from score48 import coefficient,estimate

def check(tag,d):
    files={'time':'method','dynamic':'control','fixed':'control','interaction':'control',
           'path':'channel','adapt':'channel method','gap':'channel'}
    tables={k:pd.read_csv(D/(k+'.csv'),float_precision='round_trip').set_index(
            ['clock','condition',*cols.split()],verify_integrity=True) for k,cols in files.items()}
    idx=np.flatnonzero((d['p']==2)|(d['p']==3))
    g=d['g'][idx]
    long=d['p'][idx]==2
    power=d['x'][idx,:,0]
    change=power[:,-8:].mean(1)
    masks={'first96':long,'active480':long&(np.ptp(power[:,312:].astype(float),1)>d['cut']),
           'up480':long&(change>=60),'down480':long&(change<=-60),'short480':~long,'all480':long}
    a,_,z,v,y=[u[idx] for u in pieces(d)]
    base=np.load(old.R/('base_'+tag+'.npz'))
    assert np.max(abs(y-base['driver'][idx]))<1e-8
    data={}
    replay=[]
    def residuals(key):
        if key in base.files:cache=base[key][idx]
        else:
            with np.load(old.R/('head_'+key+'.npz')) as c:cache=y-c[tag][idx]
        if key not in changed:return np.broadcast_to(cache,(2,*cache.shape)),None
        X0=baseline(tag,key,idx).astype(float)
        T=prev.prev.get(tag,key,idx)[0].astype(float)
        F=prev.get(tag,key,idx)[0].astype(float)
        beta=coefficient(key)
        matched,_=coefs(key)
        result=[]
        orig=[]
        for side,net in enumerate((T,F)):
            head=matched[side]
            direct=y-estimate(a,None,z,v,net,head)
            inherited=cache.copy()
            adj=cache.copy()
            for j in range(3):
                H,Q=blockcols(a,None,z,v,j,None,'common')
                assert H.shape[1]==38 and Q.shape[-1]==7
                db=head[j]-beta[j]
                adj[:,:,j]-=db[None,:,0]+H@db[:,1:39].T
                adj[:,:,j]-=np.sum(Q*db[None,:,39:46],axis=2)
                for branch in (0,1):
                    new=net[branch,:,:,j]
                    old_x=X0[branch,:,:,j]
                    inherited[:,:,j]-=(new-old_x)*beta[j,None,:,46+branch]
                    adj[:,:,j]-=new*head[j,None,:,46+branch]-old_x*beta[j,None,:,46+branch]
            replay.append(abs(adj-direct).max())
            replay.append(abs(inherited-(y-estimate(a,None,z,v,net,beta))).max())
            assert max(replay)<1e-7
            result.append(adj)
            orig.append(inherited)
        return np.stack(result),np.stack(orig)
    def record(key,r):
        err=np.abs(r)/np.array([20.,5.,1.])
        for c,mask in masks.items():
            stop=6 if c=='first96' else 30
            m=np.stack([err[:,mask&(g==h),:stop,:].mean((1,2)) for h in sorted(set(g[mask]))])
            data[key,c]=np.concatenate([m,m.mean(2,keepdims=True)],2)
    for key in (pre,'common','history','last','tail'):
        r,p=residuals(key)
        record(key,r)
        if key==pre:record('inherited',p)
    for f in families:
        total=0.
        for seed in seeds:
            key=f+str(seed)
            temp,_=residuals(key)
            record(key,temp)
            total=total+temp
        record(f+'_ensemble',total/3.)
        for c in masks:data[f+'_mean',c]=sum(data[f+str(s),c] for s in seeds)/3.
    base.close()
    audit=[]
    for c,mask in masks.items():
        n=len(set(g[mask]))
        boot=np.random.default_rng(4601).integers(n,size=(5000,n))
        diff=[];counts=[];ties=[]
        def compare(k,labels,x,y):
            ref=tables[k].loc[(tag,c,*labels)]
            assert int(ref.windows)==sum(mask) and int(ref.groups)==n
            change=x-y
            hits=int(np.sum(change<0))
            if hits!=int(ref.lower):
                # Floating point ambiguity cannot change any superiority criterion.
                assert k=='time' and labels[0]!=pre and abs(change.mean())<1e-10
                assert abs(hits-int(ref.lower))<=sum(abs(change)<1e-12)
                ties.append(abs(hits-int(ref.lower)))
            lo,hi=np.percentile(change[boot].mean(1),[2.5,97.5])
            diff.extend([lo-ref.lo,hi-ref.hi,change.mean()-ref.delta])
            if k!='interaction':
                if k in ('time','path'):l,r=ref['T'],ref['F']
                elif k=='gap':l,r=ref.matched_gap,ref.inherited_gap
                elif k=='adapt':l,r=ref.matched,ref.inherited
                else:l,r=ref.pretrained,ref.baseline
                diff.extend([x.mean()-l,y.mean()-r])
                if k!='gap':diff.append(1-x.mean()/y.mean()-ref.reduction)
            counts.append(k)
        T,F=data[pre,c][:,:,3].T
        compare('time',[pre],T,F)
        for key in controls+keys[1:]:
            x,y0=data[key,c][:,:,3].T
            compare('dynamic',[key],T,x)
            compare('fixed',[key],F,y0)
            if key.startswith('rand'):
                compare('time',[key],x,y0)
                compare('interaction',[key],T-F,x-y0)
        for j,channel in enumerate(('speed','pressure','temp','joint')):
            x,y0=data[pre,c][:,:,j].T
            a0,b0=data['inherited',c][:,:,j].T
            compare('path',[channel],x,y0)
            compare('adapt',[channel,'dynamic'],x,a0)
            compare('adapt',[channel,'fixed'],y0,b0)
            compare('gap',[channel],x-y0,a0-b0)
        assert len(counts)==65 and max(abs(np.array(diff)))<1e-8
        audit.append([tag,c,int(mask.sum()),n,len(counts),max(replay),max(abs(np.array(diff))),sum(ties)])
    assert sum(len(t) for t in tables.values())==2*sum(t[4] for t in audit)
    print('Independent verification complete',tag,flush=True)
    return audit

def main():
    ready()
    a,b=(old.sample(tag) for tag in tags)
    fit=prev.check_partition(a,b)
    assert np.array_equal(fit_data()['fit'],fit)
    assert str(np.load(R/'frozen.npz')['code'])==old.sig(*(R/('beta_'+m+'.npz') for m in changed))
    rows=check('original',a)+check('other',b)
    write('audit',rows,'clock condition windows groups checks replay_error max_error numerical_ties')
if __name__=='__main__':main()

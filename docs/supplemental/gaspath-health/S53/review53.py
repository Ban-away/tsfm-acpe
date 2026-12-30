"""Paired audit via the original G residuals and a direct resample of segment indices."""
import common53 as sysmod
from common53 import *
from fit46 import pieces,blockcols
from score48 import coefficient,estimate

def check(tag,d):
    specs={'effects':'control','change':'control','blocks':'control','path':'channel'}
    tables={k:pd.read_csv(D/(k+'.csv'),float_precision='round_trip').set_index(
        ['clock','condition',col],verify_integrity=True) for k,col in specs.items()}
    idx=np.flatnonzero((d['p']==2)|(d['p']==3))
    g=d['g'][idx]
    long=d['p'][idx]==2
    power=d['x'][idx,:,0]
    shift=power[:,-8:].mean(1)
    masks={'first96':long,'active480':long&(np.ptp(power[:,312:].astype(float),1)>d['cut']),
           'up480':long&(shift>=60),'down480':long&(shift<=-60),'short480':~long,'all480':long}
    a,_,z,v,y=[u[idx] for u in pieces(d)]
    base=np.load(old.R/('base_'+tag+'.npz'))
    assert np.max(abs(y-base['driver'][idx]))<1e-8
    data={}
    replay=[]
    def residuals(key):
        if key in base.files:cache=base[key][idx]
        else:
            with np.load(old.R/('head_'+key+'.npz')) as c:cache=y-c[tag][idx]
        if key not in changed:return np.broadcast_to(cache,(2,*cache.shape))
        X0=origin.baseline(tag,key,idx).astype(float)
        beta=coefficient(key)
        result=[]
        # Reconstruct R and P first. Only the three R seeds also have an H cache.
        combo=[(origin,key)]
        if key!=pre:combo.insert(0,(sysmod,'hybrid'+key[4:]))
        for module,label in combo:
            net=module.output(label,tag,idx)[0]
            head=module.fit(label)['beta']
            direct=y-estimate(a,None,z,v,net,head)
            adj=cache.copy()
            for j in range(3):
                H,Q=blockcols(a,None,z,v,j,None,'common')
                assert H.shape[1]==38 and Q.shape[-1]==7
                db=head[j]-beta[j]
                adj[:,:,j]-=db[None,:,0]+H@db[:,1:39].T
                adj[:,:,j]-=np.sum(Q*db[None,:,39:46],axis=2)
                for branch in (0,1):
                    adj[:,:,j]-=net[branch,:,:,j]*head[j,None,:,46+branch]-X0[branch,:,:,j]*beta[j,None,:,46+branch]
            replay.append(abs(adj-direct).max())
            assert max(replay)<1e-7
            result.append(adj)
        if key==pre:result=result*2
        return np.stack(result)
    def record(key,r):
        err=np.abs(r)/np.array([20.,5.,1.])
        for c,mask in masks.items():
            stop=6 if c=='first96' else 30
            m=np.stack([err[:,mask&(g==h),:stop,:].mean((1,2)) for h in sorted(set(g[mask]))])
            data[key,c]=np.concatenate([m,m.mean(2,keepdims=True)],2)
    for key in (pre,'common','history','last','tail'):record(key,residuals(key))
    for f in families:
        total=0.
        for seed in seeds:
            key=f+str(seed)
            temp=residuals(key)
            record(key,temp)
            total=total+temp
        record(f+'_ensemble',total/3.)
        for c in masks:data[f+'_mean',c]=sum(data[f+str(s),c] for s in seeds)/3.
    base.close()
    audit=[]
    for c,mask in masks.items():
        n=len(set(g[mask]))
        boot=np.random.default_rng(4601).integers(n,size=(5000,n))
        diff=[];counts=[]
        def compare(k,label,x,y):
            row=tables[k].loc[(tag,c,label)]
            assert int(row.windows)==sum(mask) and int(row.groups)==n
            change=x-y
            assert int(np.sum(change<0))==int(row.lower),(tag,c,k,label)
            lo,hi=np.percentile(change[boot].mean(1),[2.5,97.5])
            diff.extend([lo-row.lo,hi-row.hi,change.mean()-row.delta])
            if k=='effects':l,r=row.pretrained,row.baseline
            elif k=='change':l,r=row.hybrid,row.random
            else:l,r=row.pretrained,row.hybrid
            diff.extend([x.mean()-l,y.mean()-r,1-x.mean()/y.mean()-row.reduction])
            counts.append(k)
        x,y0=data[pre,c][:,:,3].T
        assert np.array_equal(x,y0)
        for key in controls+keys[1:]:
            a0,b0=data[key,c][:,:,3].T
            compare('effects',key,x,b0)
            if key.startswith('rand'):
                label='hybrid'+key[4:]
                compare('blocks',label,x,a0)
                compare('change',label,a0,b0)
        for j,ch in enumerate(('speed','pressure','temp','joint')):
            compare('path',ch,data[pre,c][:,0,j],data['rand_mean',c][:,0,j])
        assert len(counts)==33 and max(abs(np.array(diff)))<1e-8
        audit.append([tag,c,int(mask.sum()),n,len(counts),max(replay),max(abs(np.array(diff)))])
    assert sum(len(t) for t in tables.values())==2*sum(t[4] for t in audit)
    print('Independent verification complete',tag,flush=True)
    return audit

def main():
    frozen()
    a,b=(old.sample(t) for t in tags)
    ix=origin.ref.check_partition(a,b)
    assert np.array_equal(dataset()['fit'],ix)
    rows=check('original',a)+check('other',b)
    write('audit',rows,'clock condition windows groups checks replay_error max_error')

if __name__=='__main__':main()

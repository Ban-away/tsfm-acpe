"""Reconstruct new predictions from pre-existing residuals plus coefficient differences."""
from common54 import *
from score48 import estimate,coefficient

def audit(tag,tables):
    d=old.sample(tag)
    ix=np.flatnonzero((d['p']==2)|(d['p']==3))
    power=d['x'][ix,:,0]
    end=power[:,-8:].mean(1)
    late=d['p'][ix]==2
    masks={'first96':late,'active480':late&(np.ptp(power[:,312:].astype(float),1)>d['cut']),
           'up480':late&(end>=60),'down480':late&(end<=-60),'all480':late,'short480':~late}
    a=eval_data(d,ix)
    x,h,z,v,y=(a[k] for k in ('a','long','z','v','y'))
    g=d['g'][ix]
    tail=d['x'][ix,304:320,1:]-d['driver'][ix,304:320]
    assert np.array_equal(tail,a['h'][:,-16:])
    base=np.load(old.R/('base_'+tag+'.npz'))
    err=[]
    def original(key):
        if key in base.files:return base[key][ix]
        with np.load(old.R/('head_'+key+'.npz')) as f:return y-f[tag][ix]

    def build(key):
        if key in linear:return np.stack([original(key)]*2)
        q=readfit(key)['beta']
        if key in keys:
            net=fixed_net(tag,ix,key)
            before=old_beta(key)
            prev=original(key)
            if key in changed:
                former=coefficient(key)
                vals=s51.baseline(tag,key,ix).astype(float)
                for j in range(3):
                    H,X=blockcols(x,None,z,v,j,None,'common')
                    db=before[j]-former[j]
                    prev[:,:,j]-=db[None,:,0]+H@db[:,1:39].T+np.sum(X*db[None,:,39:46],2)
                    for l in (0,1):
                        prev[:,:,j]-=(net[l,:,:,j]*before[j,None,:,46+l]-
                                     vals[l,:,:,j]*former[j,None,:,46+l])
            err.append(abs(prev-(y-estimate(x,None,z,v,net,before))).max())
            adj=prev.copy()
            for j in range(3):
                H,X=blockcols(x,None,z,v,j,None,'common')
                # Fit order [intercept, common(38), terminal(16), power(7), two outputs].
                db=np.c_[q[j,:,:39],q[j,:,55:]]-before[j]
                change=db[None,:,0]+H@db[:,1:39].T+tail[:,:,j]@q[j,:,39:55].T
                change+=np.sum(X*db[None,:,39:46],axis=2)
                for l in (0,1):change+=net[l,:,:,j]*db[None,:,46+l]
                adj[:,:,j]-=change
        else:
            # Independently insert only the non-duplicated supplementary columns into tail.
            net=None
            prev=original('tail')
            adj=prev.copy()
            before=old_beta('tail')
            for j in range(3):
                H,X=blockcols(x,None,z,v,j,None,'common')
                Z=h if key=='history_tail' else tail[:,-4:,j].mean(1,keepdims=True)
                db=np.c_[q[j,:,:55],q[j,:,-7:]]-before[j]
                change=db[None,:,0]+H@db[:,1:39].T+tail[:,:,j]@db[:,39:55].T
                change+=Z@q[j,:,55:-7].T+np.sum(X*db[None,:,55:],axis=2)
                adj[:,:,j]-=change
        err.append(np.max(abs(adj-(y-apply(a,net,key,q)))))
        assert max(err)<1e-7,(tag,key,max(err))
        return np.stack([adj,prev])

    blocks={}
    def store(key,r):
        e=np.abs(r)
        for c,m in masks.items():
            b=6 if c=='first96' else 30
            s=np.stack([e[:,m&(g==k),:b,:].mean((1,2)) for k in sorted(set(g[m]))])
            blocks[key,c]=np.concatenate([s,(s/np.array([20.,5.,1.])).mean(2,keepdims=True)],2)
    for k in (pre,)+linear+extra:store(k,build(k))
    for f in families:
        sums=0.
        for seed in seeds:
            k=f+str(seed)
            r=build(k);store(k,r)
            sums=sums+r
        store(f+'_ensemble',sums/3.)
        for c in masks:blocks[f+'_mean',c]=sum(blocks[f+str(s),c] for s in seeds)/3.
    base.close()
    rows=[]
    for c,m in masks.items():
        n=len(set(g[m]));w=int(m.sum())
        pick=np.random.default_rng(4601).integers(n,size=(5000,n))
        diff=[];checks=[]
        def test(name,labs,left,right):
            row=tables[name].loc[(tag,c,*labs)]
            assert int(row.windows)==w and int(row.groups)==n
            u=left-right
            assert int((u<0).sum())==int(row.lower),(name,tag,c,labs)
            lo,hi=np.percentile(u[pick].mean(1),[2.5,97.5])
            diff.extend([u.mean()-row.delta,lo-row.lo,hi-row.hi])
            if name=='gap':l,r=row.new_gap,row.old_gap
            elif name=='change':l,r=row.with_tail,row.without_tail
            else:l,r=row.pretrained,row.baseline
            diff.extend([left.mean()-l,right.mean()-r])
            if name!='gap':diff.append(1-left.mean()/right.mean()-row.reduction)
            checks.append(name)
        p=blocks[pre,c]
        for key in controls+keys[1:]+extra:
            q=blocks[key,c]
            test('effects',[key],p[:,0,3],q[:,0,3])
            for j,ch in enumerate(channels[:3]):test('path',[key,ch],p[:,0,j],q[:,0,j])
        for key in keys+summary:
            q=blocks[key,c]
            for j in (2,3):
                test('change',[key,channels[j]],q[:,0,j],q[:,1,j])
                if key!=pre:test('gap',[key,channels[j]],p[:,0,j]-q[:,0,j],p[:,1,j]-q[:,1,j])
        gap=max(abs(np.array(diff)))
        assert len(checks)==146 and gap<1e-8,(tag,c,gap)
        rows.append((tag,c,w,n,len(checks),max(err),gap))
    print('AUDIT',tag,max(err),flush=True)
    return rows

def main():
    guard=lock('review')
    frozen()
    spec={'effects':'control','path':'control channel','change':'model channel','gap':'control channel'}
    tables={k:pd.read_csv(D/(k+'.csv'),float_precision='round_trip').set_index(
        ['clock','condition',*v.split()],verify_integrity=True) for k,v in spec.items()}
    rows=audit('original',tables)+audit('other',tables)
    assert sum(v[4] for v in rows)==sum(len(t) for t in tables.values())
    write('audit',rows,'clock condition windows groups checks replay_error max_error')

if __name__=='__main__':main()

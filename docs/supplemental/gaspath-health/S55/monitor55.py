"""S55. Seal every limit before accessing late monitoring outcomes. No optimization."""
from common55 import *
from score46 import limit
from split45 import apply as power_path
from functools import lru_cache
from transfer46 import coefficients

def sig():
    return old.sig(D/'common55.py',D/'cache55.py',D/'monitor55.py',D/'protocol.md',
                   old.O/'param2.npz',s.R/'frozen.npz',*(cache(m) for m in changed))
def sealed():
    with np.load(R/'sealed.npz') as f:
        assert str(f['src'])==sig() and tuple(f['method'])==names+ens
        return dict(zip(names+ens,f['bounds']))

def data(part):
    tag='original' if part=='cal' else part
    d=old.sample(tag)
    i=calix(d) if part=='cal' else s.select(d,tag)
    assert (d['folds'][i]==4).all() if tag=='original' else np.all(d['p'][i]>=2)
    if part=='cal':assert (d['p'][i]==1).all()
    else:assert (d['p'][i]>=2).all()
    # The scoring target is kept out of every design matrix.
    x=d['x'][i].copy()
    v=d['driver'][i]
    y=(x[:,320:,1:].astype(float).reshape(-1,30,16,3).mean(2)
       -v[:,320:].astype(float).reshape(-1,30,16,3).mean(2))
    x[:,320:,1:]=0
    u=dict(x=x,driver=v,c=d['c'][i])
    with np.load('runs/s45_codex/path.npz') as f:
        knots,b=f['K'][4],f['B'][4]
    err=0.
    for j in range(0,len(i),256):
        z=slice(j,j+256)
        err=max(err,abs(power_path(u,z,knots,b)-v[z]).max())
    assert err<.001,err
    a,long,z,q,_=s.pieces(u)
    h=x[:,:320,1:]-v[:,:320]
    assert np.array_equal(h,s.inputs(d,i))
    assert np.isfinite(h).all() and not x[:,320:,1:].any()
    # Future-power intervention cannot affect earlier block designs.
    j=s.sample13(len(i))
    for stop in (1,6,29):
        tmp={k:o[j].copy() for k,o in u.items()}
        t=320+16*stop
        tmp['x'][:,t:,0]+=150
        vv=power_path(tmp,slice(None),knots,b).astype(v.dtype)
        assert np.array_equal(vv[:,:t],tmp['driver'][:,:t])
        tmp['driver']=vv
        aa,ll,zz,qq,_=s.pieces(tmp)
        assert np.array_equal(a[j],aa) and np.array_equal(long[j],ll)
        for ch in range(3):
            one=s.blockcols(aa,None,zz,qq,ch,None,'common')[1]
            two=s.blockcols(a[j],None,z[j],q[j],ch,None,'common')[1]
            assert np.array_equal(one[:,:stop],two[:,:stop])
    meta=(d['g'][i],d['p'][i],d['active'][i])
    return i,dict(a=a,long=long,z=z,v=q,h=h),y,meta,err

def predictions(part,source,i,a,y):
    tag='original' if part=='cal' else part
    params=coefficients(2)
    base=np.load(old.R/('base_'+tag+'.npz'))
    assert abs(y-base['driver'][i]).max()<1e-8
    def get(m):
        if m in linear:
            if m in ('common','history'):
                r=base[m][i]
                beta=params['allfit_'+m]
            else:
                with np.load(old.R/('head_'+m+'.npz')) as f:
                    r=y-f[tag][i]
                    beta=f['beta']
            # Independently verify row order for each unchanged regression.
            for j in range(3):
                k='history' if m=='history' else 'common'
                A,X=s.blockcols(a['a'],a['long'],a['z'],a['v'],j,None,k)
                if m=='last':A=np.c_[A,a['h'][:,-1,j],a['h'][:,-4:,j].mean(1)]
                if m=='tail':A=np.c_[A,a['h'][:,-16:,j]]
                assert abs(y[:,:,j]-s.predict(A,X,beta[j])-r[:,:,j]).max()<1e-8,m
            return r
        net=None
        if m in keys:
            net=calnet(m,i,source) if part=='cal' else s.fixed_net(tag,i,m)
        return y-s.apply(a,net,m,s.readfit(m)['beta'])
    for m in (pre,)+linear+extra:yield m,get(m)
    for fam in families:
        avg=0.
        for seed in seeds:
            m=fam+str(seed)
            r=get(m)
            avg=avg+r/3.
            yield m,r
        yield fam+'_ensemble',avg
    base.close()

def missing_checks():
    t=pd.concat([csv(D,'cache'+str(k)) for k in range(2)])
    assert len(t)==10 and set(t.model)==set(keys)
    assert (t.probes==13).all() and t.filter(regex='error$').max().max()<.003
    assert (t[t.model.isin(changed)].new_windows==7859).all() and t.new_windows.sum()==31436
    assert all(len(t[(t.gpu==c)&(t.new_windows>0)])==2 for c in (0,1))

def seal():
    guard=lock('seal')
    src=setup(True)
    gap=check_partition()
    missing_checks()
    if (R/'sealed.npz').exists():
        sealed()
        return
    i,a,y,(g,phase,active),err=data('cal')
    assert len(g)==7859 and (phase==1).all()
    existing=csv(old.D,'limits').set_index('method')
    weights=old.weights(g)
    rows=[];bounds={};values={}
    for m,r in predictions('cal',src,i,a,y):
        z=r.mean(1)
        L,B=limit(z,g)
        F=(abs(z)/L>B).any(1)
        share=weights@F
        assert L.min()>0 and B>0 and 0<=share<=.01+1e-12
        v=np.r_[L,B,L*B,share]
        if m in linear:
            assert abs(v-existing.loc[m].to_numpy(float)).max()<1e-8
        rows.append([m,*v])
        values[m]=z
        bounds[m]=v
    assert set(bounds)==set(names+ens)
    write('limits',rows,'model N P T joint boundN boundP boundT calibration')
    write('isolation',[[28,27,8719,17,len(g),41,0,gap,err]],'source_groups fit_groups fit_windows cal_groups cal_windows late_groups overlap gap_seconds path_error')
    s.save(R/'sealed.npz',src=sig(),method=names+ens,bounds=np.stack([bounds[m] for m in names+ens]),
           g=g,i=i,**values)
    sealed()
    print("Sealed",len(bounds),"fixed calibration limits",flush=True)

def mark(r,b):
    z=r.mean(1)
    L,B=b[:3],b[3]
    flag=(abs(z)/L>B)
    F=flag.any(1)
    hits=[];reach=[];blocked=[]
    for w in [np.ones(30),(np.arange(30)*16+8.5)/480]:
        shift=w[:,None]*amp
        c=sum(.5*((sgn*z+shift.mean(0))/L>B) for sgn in (-1,1))
        reach.append(c)
        blocked.append(c*F[:,None])
        hits.append(c*~F[:,None])
    return np.column_stack([F,*hits,abs(z),flag,*reach,*blocked])

@lru_cache(None)
def boot(n):
    j=np.random.default_rng(4601).integers(n,size=(5000,n))
    return np.asarray([np.bincount(a,minlength=n) for a in j])/n

def score():
    guard=lock('score')
    src=setup()
    cuts=sealed()
    assert (R/'CACHED').exists()
    rows=[];pairs=[];details=[];replay=[]
    ref=csv(s.D,'effects').set_index(['clock','condition','control'])
    prior=csv(old.D,'metrics').set_index(['method','sample','phase','subset'])
    for tag in tags:
        i,a,y,(g,p,active),err=data(tag)
        masks={'all':p==2,'active':(p==2)&active}
        summary={};raw={};stored={}
        for m,r in predictions(tag,src,i,a,y):
            assert np.isfinite(r).all() and r.shape==(len(i),30,3)
            e=(abs(r).mean(1)/amp).mean(1)
            V=np.column_stack([mark(r,cuts[m]),e])
            for sub,w in masks.items():
                summary[sub,m]=old.by(V[w],g[w])
            stored[m]=r.mean(1)
            if m in (pre,'tail','tcn_ensemble'):raw[m]=r
        for sub,w in masks.items():
            n=len(np.unique(g[w]))
            meta=[tag,sub,int(w.sum()),n]
            for fam in families:
                summary[sub,fam+'_mean']=np.mean([summary[sub,fam+str(k)] for k in seeds],axis=0)
            t=summary[sub,pre]
            assert t.shape==(n,26)
            s54=[];s47=[]
            for m in names+ens+means:
                v=summary[sub,m];z=v.mean(0)
                rows.append([*meta,m,*z[:7]])
                for k,code in enumerate(('N','P','T')):
                    details.append([*meta,m,code,z[7+k],z[10+k],z[13+k],z[19+k],z[16+k],z[22+k]])
                if m in linear:
                    s47.append(abs(z[:7]-prior.loc[(m,tag,'late',sub),list(measures)].to_numpy(float)).max())
                if m==pre:continue
                rr=ref.loc[(tag,sub+'480',m)]
                s54.append(max(abs(t[:,-1].mean()-rr.pretrained),abs(z[-1]-rr.baseline)))
                delta=t[:,:7]-v[:,:7]
                ci=np.quantile(boot(n)@delta,[.025,.975],axis=0)
                for j,measure in enumerate(measures):
                    gain=delta[:,j]*(-1 if j==0 else 1)
                    pairs.append([*meta,m,measure,t[:,j].mean(),z[j],delta[:,j].mean(),
                                  *ci[:,j],int(sum(gain>1e-12)),int(sum(gain< -1e-12))])
            assert len(s47)==4 and len(s54)==21 and max(s47+s54)<1e-8
            replay.append([*meta,len(s47)*7,max(s47),len(s54),max(s54),err])
        path=R/(tag+'.npz')
        if not path.exists():
            s.save(path,src=sig(),g=g,phase=p,active=active,i=i,**stored,**{'blocks_'+m:v for m,v in raw.items()})
        else:
            with np.load(path) as f:
                assert str(f['src'])==sig()
                for m,v in stored.items():assert np.array_equal(f[m],v)
        del a,y,stored,raw
        print('S54 + S47 CHECKED',tag,flush=True)
    meta='clock subset windows groups '
    write('metrics',rows,meta+'model '+' '.join(measures))
    write('contrasts',pairs,meta+'control metric candidate baseline delta lo hi better worse')
    write('distance',details,meta+'model channel absolute_mean channel_bg const_reach const_blocked ramp_reach ramp_blocked')
    write('replay',replay,meta+'old_metrics old_error s54_checks s54_error path_error')

if __name__=='__main__':
    assert sys.argv[1] in ('seal','score')
    (seal if sys.argv[1]=='seal' else score)()

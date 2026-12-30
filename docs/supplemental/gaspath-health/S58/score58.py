from common58 import *
from score46 import limit
base='history_tail'
T='add_'+pre
I='sep_'+pre
fam=('add_rand','add_tcn','add_gru','sep_rand')
mods=('bias','levels')+tuple('add_'+k for k in keys)+tuple('sep_'+k for k in changed)
ensembles=tuple(f+'_ensemble' for f in fam)
def code():
    return old.sig(out/'score58.py',out/'protocol.md',out/'internal58.py',out/'common58.py',s.R/'frozen.npz',R/'sealed.npz',
                   *(work/f'fold{k}.npz' for k in range(4)),*(path('fit',m) for m in changed))
def trainset():
    a=s.fitted_data()
    n=len(a['fit']);r=np.empty((n,30,3));cnt=np.zeros(n,int);rows=[]
    for k in range(4):
        with np.load(work/f'fold{k}.npz') as f:
            j=f['idx']
            assert str(f['src'])==stamp() and np.array_equal(j,np.flatnonzero(a['fold']==k))
            u={key:a[key][j] for key in ('a','v','z','long','h')}
            assert abs(a['y'][j]-s.apply(u,None,base,f['beta'])-f['r']).max()<1.e-7
            r[j]=f['r'];cnt[j]+=1
            rows.append([k,*f['stats']])
    assert (cnt==1).all()
    table('folds',rows,'fold train held map_groups held_groups overlaps driver_error train_error cut_error replay_error')
    return a,r.mean(1)

def features(tag,i,h,src,a=None):
    assert h.shape==(len(i),320,3)
    yield 'bias',np.zeros((len(i),3,0))
    yield 'levels',np.stack([h[:,-k:].astype(float).mean(1) for k in (16,80,160,320)],axis=-1)
    def four(v):
        x=v.astype(float)
        return np.concatenate([x.mean(2),x[:,:,:6].mean(2)-x[:,:,6:].mean(2)],axis=0).transpose(1,2,0)
    for k in keys:
        v=raw(k,a) if tag=='fit' else calnet(k,i,src) if tag=='cal' else s.fixed_net(tag,i,k)
        yield 'add_'+k,four(v)
        if k in changed:
            v=v.copy();v[0]=read(tag,k,i)[0]
            yield 'sep_'+k,four(v)

def estimate(x,b):
    return np.einsum('njk,jk->nj',x,b[:,1:])+b[:,0]
def train():
    src=start()
    if (work/'beta.npz').exists():coeff();return
    a,y=trainset()
    w=old.weights(a['g']);rows=[];b={}
    for m,x in features('fit',a['fit'],a['h'],src,a):
        if m.startswith('sep_'):continue
        params=[];err=0.
        for j,L in enumerate((3.,1.,.15)):
            X=x[:,j]
            mu=w@X
            sd=np.sqrt(w@((X-mu)**2)).clip(1.e-6)
            A=np.c_[np.ones(len(X)),(X-mu)/sd]
            reg=np.eye(A.shape[1])*.0053;reg[0,0]=0
            wt=w
            for _ in range(10):
                H=A.T*wt
                z=np.linalg.solve(H@A+reg,H@y[:,j])
                wt=w*np.minimum(1,L/np.maximum(1.e-7,abs(A@z-y[:,j])))
            p=z[1:]/sd
            params.append(np.r_[z[0]-mu@p,p])
            err=max(err,abs(A@z-X@p-params[-1][0]).max())
        assert err<1e-8
        b[m]=np.stack(params)
        rows.append([m,len(w),x.shape[2],err])
    assert len(b)==12
    table('fit',rows,'model windows columns replay')
    s.save(work/'beta.npz',src=code(),**b)
    coeff()
    print('FROZEN',len(b),flush=True)
def coeff():
    with np.load(work/'beta.npz') as f:
        assert str(f['src'])==code()
        return {k:f[k] for k in f.files if k!='src'}
def corrections(tag,i,h,src):
    b=coeff()
    z={m:estimate(x,b[m.replace('sep_','add_')]) for m,x in features(tag,i,h,src)}
    assert set(z)==set(mods)
    for k in fam:z[k+'_ensemble']=sum(z[k+str(seed)]/3. for seed in seeds)
    return z
def sealcode():
    return old.sig(work/'beta.npz',*(path('cal',m) for m in changed),out/'score58.py')
def sealed():
    with np.load(work/'cuts.npz') as f:
        assert str(f['src'])==sealcode()
        return dict(zip(f['models'].tolist(),f['cuts']))
def seal():
    src=start()
    if (work/'cuts.npz').exists():sealed();return
    i,a,y,(g,p,act),err=q.data('cal')
    r=y-s.apply(a,None,base,s.readfit(base)['beta'])
    with np.load(R/'sealed.npz') as f:
        assert np.array_equal(i,f['i']) and np.array_equal(g,f['g']) and abs(r.mean(1)-f[base]).max()<1e-8
    w=old.weights(g)
    oldcut=q.sealed()[pre]
    rows=[];cuts={}
    for m,e in corrections('cal',i,a['h'],src).items():
        z=(r-e[:,None,:]).mean(1)
        L,B=limit(z,g)
        def share(u,v):return w@((abs(z)/u>v).any(1))
        cost=share(L,B)
        assert L.min()>0 and cost<=.01+1e-12
        def Q(t):
            j=np.argsort(t,kind='stable')
            return t[j[np.searchsorted(np.cumsum(w[j]),.99)]]
        assert abs(np.r_[[Q(abs(u)) for u in z.T],Q((abs(z)/L).max(1))]-np.r_[L,B]).max()<1e-8
        cuts[m]=np.r_[L,B,L*B,cost]
        rows.append([m,*cuts[m],share(oldcut[:3],oldcut[3])])
    table('limits',rows,'model N P T joint boundN boundP boundT calibration fixed_T54')
    s.save(work/'cuts.npz',src=sealcode(),models=list(cuts),cuts=np.stack(list(cuts.values())))
    sealed()
    print('SEALED',len(cuts),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='train':train()
    elif sys.argv[1]=='seal':seal()
    elif sys.argv[1]=='review':
        from assess58 import review
        review()
    else:raise ValueError(sys.argv[1])

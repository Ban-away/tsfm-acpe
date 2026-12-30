from common57 import *
from score46 import limit
def delta(tag,key,i,base):
    alt,stats=read(tag,key,i)
    coef=s.readfit(key)['beta'][:,:,-2].T
    # Only the original high-rate column is replaced. All regressors stay frozen.
    return (alt.astype(float)-base[0])*coef
def news(d):
    for kind in ('I','O'):
        d[kind+'_ensemble']=sum(d[kind+'_'+k]/3 for k in changed[1:])
    return d
def cal_sig():
    return old.sig(out/'seal57.py',out/'common57.py',out/'internal57.py',out/'protocol.md',
                   *(path('cal',m) for m in changed),R/'sealed.npz',s.R/'frozen.npz')
def load():
    with np.load(work/'sealed.npz') as f:
        assert str(f['src'])==cal_sig()
        return dict(zip(f['methods'].tolist(),f['bounds']))
def freeze():
    src=start()
    if (work/'sealed.npz').exists():load();return
    orig=q.sealed()
    rows=[];mats={}
    with np.load(R/'sealed.npz') as f:
        i=f['i'];g=f['g'];z={}
        assert len(i)==7859 and len(set(g))==17
        for key in changed:
            base=calnet(key,i,src)
            diff=delta('cal',key,i,base)
            for a,kind in enumerate(('I','O')):
                z[kind+'_'+key]=f[key]-diff[a].mean(1)
    for name,x in news(z).items():
        L,B=limit(x,g)
        def bg(a,b):return old.weights(g)@((abs(x)/a>b).any(1))
        actual=bg(L,B);fixed=bg(orig[pre][:3],orig[pre][3])
        assert L.min()>0 and actual<=.01+1e-12
        # Check the weighted empirical quantile by explicitly sorting.
        def Q(t):
            j=np.argsort(t,kind='stable')
            return t[j[np.searchsorted(np.cumsum(old.weights(g)[j]),.99)]]
        assert abs(np.r_[[Q(abs(y)) for y in x.T],Q((abs(x)/L).max(1))]-np.r_[L,B]).max()<1e-8
        mats[name]=np.r_[L,B,L*B,actual]
        rows.append([name,*mats[name],fixed])
    assert len(mats)==10
    table('limits',rows,'model N P T joint boundN boundP boundT calibration fixed_calibration')
    s.save(work/'sealed.npz',src=cal_sig(),methods=list(mats),bounds=np.stack(list(mats.values())))
    load()
    print('SEALED',len(mats))
if __name__=='__main__':freeze()

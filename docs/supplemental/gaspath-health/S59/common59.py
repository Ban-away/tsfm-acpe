"""Frozen S54 designs. D=original trajectory, F=branch-wise mean over all 30 blocks."""
from common55 import *
import monitor55 as q
from score46 import limit
out=Path('reports/s59_codex')
work=Path('runs/s59_codex')
mods=keys+ens
nets=mods+means
allmodels=names+ens+means
channels=('speed','pressure','temp','risk')
conds=('first96','active480','all480','up480','down480','short480')
def table(name,rows,cols):
    f=pd.DataFrame(rows,columns=cols.split())
    assert len(f)>0 and f.notna().all().all() and np.isfinite(f.select_dtypes('number')).all().all()
    f.to_csv(out/(name+'.csv'),index=False,float_format='%.16g')
def stamp():
    return old.sig(out/'protocol.md',out/'common59.py',s.R/'frozen.npz',R/'sealed.npz',D/'monitor55.py')
def start(deep=False):
    assert old.sig(out/'protocol.md')=='c4a621b4bd3d321e8a1aab2c90ecffaf3be286d83ebdd5b82423c6c5a586ec2d'
    assert (R/'VERIFIED').exists() and Path('runs/s58_codex/VERIFIED').exists()
    src=setup(deep)
    q.sealed()
    return src
def sealed():
    with np.load(work/'cuts.npz') as f:
        assert str(f['src'])==stamp() and tuple(f['methods'])==mods
        return dict(zip(mods,f['cuts']))
def check():
    src=start(True)
    gap=check_partition()
    proof=csv(Path('reports/s58_codex'),'origin')
    assert proof.windows.sum()==52315 and proof.initial_error.max()==proof.series_error.max()==0
    assert proof.driver_error.max()<.001
    if (work/'cuts.npz').exists():sealed();return
    oldcuts=q.sealed()
    i,a,y,(g,p,_),path_error=q.data('cal')
    assert len(i)==7859 and (p==1).all()
    checks=[];z={};cuts={};rows=[]
    with np.load(R/'sealed.npz') as f:
        assert np.array_equal(f['i'],i) and np.array_equal(f['g'],g)
        for k in keys:
            v=calnet(k,i,src).astype(float)
            b=s.readfit(k)['beta']
            mean=v.mean(axis=2,keepdims=True)
            flat=np.broadcast_to(mean,v.shape)
            x=y-s.apply(a,v,k,b)
            r=y-s.apply(a,flat,k,b)
            corr=np.einsum('anbj,jba->nbj',v-mean,b[:,:,-2:])
            for j in range(3):
                h,u=s.design(a,v,j,k)
                h1,u1=s.design(a,flat,j,k)
                assert np.array_equal(h,h1) and np.array_equal(u[:,:,:7],u1[:,:,:7])
                assert np.array_equal(u[:,:,7:],v[:,:,:,j].transpose(1,2,0))
            checks.extend([abs(x.mean(1)-f[k]).max(),abs(r-x-corr).max(),abs(flat.mean(2)-v.mean(2)).max()])
            z[k]=r.mean(1)
    assert max(checks)<1e-7
    for fam in families:z[fam+'_ensemble']=sum(z[fam+str(t)]/3 for t in seeds)
    w=old.weights(g)
    def quant(x):
        j=np.argsort(x,kind='stable')
        return x[j[np.searchsorted(np.cumsum(w[j]),.99)]]
    for k in mods:
        L,B=limit(z[k],g)
        def share(l,b):return w@((abs(z[k])/l>b).any(1))
        cost=share(L,B);base=oldcuts[k]
        assert cost<=.01+1e-12 and L.min()>0
        assert abs(np.r_[[quant(abs(u)) for u in z[k].T],quant((abs(z[k])/L).max(1))]-np.r_[L,B]).max()<1e-8
        cuts[k]=np.r_[L,B,L*B,cost]
        rows.append([k,*cuts[k],share(base[:3],base[3]),base[7]])
    table('limits',rows,'model N P T joint boundN boundP boundT calibration fixed_D original')
    table('isolation',[[len(i),len(set(g)),gap,int(proof.windows.sum()),path_error,max(checks)]],
              'cal_windows cal_groups gap_seconds historical_checks power_error replay')
    s.save(work/'cuts.npz',src=stamp(),methods=list(mods),cuts=np.stack([cuts[m] for m in mods]))
    sealed()
    print('SEALED',len(cuts),max(checks),flush=True)
if __name__=='__main__':check()

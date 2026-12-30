"""S56: no new thresholds or inference. All changes are rates, before display in pp."""
from common55 import *
from monitor55 import sealed,sig,boot
out=Path('reports/s56_codex')
assert old.sig(out/'protocol.md')=='a813c89a66fb202238993a3ad16fcb773aeb2ca0ee6d95a99097141181d2eef2'
assert (R/'VERIFIED').exists()
setup(True)
check_partition()
B=sealed()
ref=csv(D,'contrasts').set_index(['clock','subset','control','metric'],verify_integrity=True)
assert len(B)==19 and len(ref)==588
def metric(z,b,cal):
    L,K=b[:3],b[3]
    F=(abs(z)/L>K).any(1)
    if cal:return F[:,None].astype(float)
    parts=[F]
    for a in (amp,amp*(481/960)):
        h=sum(((a+s*z)/L>K)*.5 for s in (1,-1))
        # A second event calculation using physical limits and signed margins.
        f=(abs(z)>L*K).any(1)
        q=np.mean([(L*K-s*z<a) for s in (1,-1)],0)
        assert np.array_equal(f,F) and np.array_equal(h,q)
        parts.append(h*(~F[:,None]))
    return np.column_stack(parts)
def save(name,rows,h):
    table=pd.DataFrame(rows,columns=h.split())
    assert table.notna().all().all()
    table.to_csv(out/(name+'.csv'),index=False,float_format='%.15g')
rows=[];calcost=[];checks=[]
for tag in ('cal',)+tags:
    cal=tag=='cal'
    with np.load(R/('sealed.npz' if cal else tag+'.npz')) as f:
        assert str(f['src'])==sig()
        d={k:f[k] for k in B}
        g=f['g']
        with np.load(old.O/('offset.npz' if tag=='other' else 'episodes.npz')) as a:
            i=np.flatnonzero(a['p']==1 if cal else a['p']>=2)
            assert np.array_equal(i,f['i']) and np.array_equal(g,a['g'][i])
            idx={'cal':np.ones(len(i),bool)} if cal else {'all':a['p'][i]==2,'active':(a['p'][i]==2)&a['active'][i]}
    first=metric(d[pre],B[pre],cal)
    arms={}
    for m in B:
        if m==pre:continue
        arms[m]=np.stack([first,metric(d[pre],B[m],cal),metric(d[m],B[pre],cal),metric(d[m],B[m],cal)],1)
    for fam in families:
        arms[fam+'_mean']=np.mean([arms[fam+str(k)] for k in seeds],0)
    for sub,w in idx.items():
        grp=g[w]; n=len(set(grp))
        if not cal:
            ix=np.random.default_rng(4601).integers(n,size=(5000,n))
            err=0.
        for m,X in arms.items():
            u=old.by(X[w],grp)
            mu=u.mean(0)
            if cal:
                assert mu[0,0]<=.01 and mu[3,0]<=.01 and abs(mu[0,0]-B[pre][-1])<1e-8
                calcost.append([m,*mu[:,0]])
                continue
            TT,TC,CT,CC=u.transpose(1,0,2)
            ca=TC-CC;ta=TT-CT
            res=(ca+ta)/2
            bounds=((CT-CC)+(TT-TC))/2
            parts=np.stack([TT-CC,ca,ta,res,bounds],1)
            assert np.max(abs(res+bounds-(TT-CC)))<1e-12
            base=boot(n)@parts.reshape(n,-1)
            ci=np.quantile(base,[.025,.975],axis=0).reshape(2,5,7)
            # Independent empirical resample for all components and reconstructions.
            for j,k in enumerate(measures):
                rr=ref.loc[tag,sub,m,k]
                v=parts[:,:,j]
                alt=np.quantile(v[ix].mean(1),[.025,.975],0)
                err=max(err,np.max(abs(alt-ci[:,:,j])),np.max(abs(
                    np.r_[mu[0,j],mu[3,j],v[:,0].mean(),alt[:,0]]-
                    rr[['candidate','baseline','delta','lo','hi']].to_numpy(float))))
                rows.append([tag,sub,m,k,n,int(w.sum()),*mu[:,j],*np.vstack([v.mean(0),alt]).T.ravel()])
        if not cal:
            assert err<1e-8,err
            checks.append([tag,sub,len(arms)*7,err])
            print(tag,sub,n,err,flush=True)
assert len(rows)==588 and len(calcost)==21
save('effects',rows,'clock subset control metric groups windows TT TC CT CC '+' '.join(k+suf for k in ('total','at_C','at_T','residual','limit') for suf in ('','_lo','_hi')))
save('calibration',calcost,'control TT TC CT CC')
save('audit',checks,'clock subset checks error')

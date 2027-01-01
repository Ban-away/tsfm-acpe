"""Independent reconstruction by augmented least squares. No new settings or selection."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.linalg import lstsq
from itertools import combinations_with_replacement
D=Path('reports/s64_codex')
R=Path('runs/s64_codex')
d=np.load(R/'fit.npz')
x,g,h,f=[d[i] for i in ('x','g','active','fold')]
assert len(g)==8719 and len(np.unique(g))==27
r=pd.read_csv(D/'relation.csv')
q=pd.read_csv(D/'folds.csv')
diff=[];records=[];margins=[]
def center(z,w):
    mean=np.average(z,axis=0,weights=w)
    sd=np.sqrt(np.average((z-mean)**2,axis=0,weights=w))
    return mean,sd
for p in [0,1,2]:
    signals=x[:,:,[0,1,3,5]].copy()
    if p==0:signals[:,:,1:3]=(signals[:,:,1:3]+x[:,:,[2,4]])*.5
    if p==2:signals=x[:,:,[0,2,4,5]]
    v=np.concatenate([signals[:,:30],signals[:,1:]-signals[:,:30]],2)
    inc=x[:,1:,6:]-x[:,:30,6:]
    total=np.full((len(g),2),np.nan)
    for k in range(4):
        tr=f!=k
        group_id,idx,count=np.unique(g[tr],return_counts=True,return_inverse=True)
        weight=np.repeat(1/count[idx],30)/(30*len(group_id))
        assert set(group_id).isdisjoint(set(g[~tr]))
        mu,sd=center(v[tr].reshape(-1,8),weight)
        def matrix(which):
            z=(v[which].reshape(-1,8)-mu)/sd
            return np.column_stack([z]+[z[:,a]*z[:,b] for a,b in combinations_with_replacement(range(8),2)]+[inc[which,:,0].ravel()])
        A=matrix(tr);B=matrix(~tr)
        mu2,sd2=center(A,weight)
        z=(A-mu2)/sd2; u=(B-mu2)/sd2
        y=inc[tr,:,1].ravel();t=inc[~tr,:,1].ravel()
        ym=np.average(y,weights=weight)
        e=weight**.5
        for j,n in enumerate([44,45]):
            H=np.vstack([e[:,None]*z[:,:n],np.eye(n)*np.sqrt(.0053)])
            b=np.r_[(y-ym)*e,np.zeros(n)]
            a=lstsq(H,b,lapack_driver='gelsy')[0]
            total[~tr,j]=np.abs(t-ym-u[:,:n]@a).reshape(-1,30).mean(1)
            if j==0:
                res=y-ym-z[:,:n]@a
        raw=np.average(z[:,-1]*(y-ym),weights=weight)/sd2[-1]
        partial=np.average(z[:,-1]*res,weights=weight)/sd2[-1]
        check=q[(q.pair==p)&(q.fold==k)].iloc[0]
        diff.append(abs(a[-1]/sd2[-1]-check.slope))
        masked=(~tr)&h
        arm=np.mean([total[masked&(g==i)].mean(0) for i in np.unique(g[masked])],0)
        diff.extend(abs(arm-[check.base,check.plus]))
        assert np.sign(partial)==np.sign(a[-1])
        records.append([p,k,raw,partial,a[-1]/sd2[-1]])
    assert np.isfinite(total).all()
    for scope,mask in [('active',h),('all',np.ones(len(g),bool))]:
        seg=np.array([total[(g==i)&mask].mean(0) for i in np.unique(g[mask])])
        rows=np.random.default_rng(4601).integers(len(seg),size=(5000,len(seg)))
        counts=np.stack([np.bincount(b,minlength=len(seg))/len(seg) for b in rows])
        a,b=seg.mean(0);delta=seg[:,1]-seg[:,0]
        lo,hi=np.percentile(counts@delta,[2.5,97.5])
        old=r[(r.pair==p)&(r.scope==scope)].iloc[0]
        diff.extend(abs(np.array([a,b,1-b/a,b-a,lo,hi])-old[['base','plus','gain','delta','lo','hi']].to_numpy()))
        if p==0 and scope=='active':
            # Post hoc diagnostic only. Same primary losses and paired draws, not a replacement endpoint.
            margins=[b-.97*a,*np.percentile(counts@(seg[:,1]-.97*seg[:,0]),[2.5,97.5])]
assert max(diff)<1e-8
pd.DataFrame(records,columns=['pair','fold','unadjusted_slope','scaled_partial_covariance','conditional_slope']).to_csv(D/'sign.csv',index=False)
pd.DataFrame([[len(diff),max(diff),*margins]],columns='quantities max_error gap_to_3pct lo hi'.split()).to_csv(D/'verified.csv',index=False)
print('independent',len(diff),max(diff),margins)
print('sign',records[:4])

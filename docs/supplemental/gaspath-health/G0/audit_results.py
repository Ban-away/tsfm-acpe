"""Reconcile S20 cached windows and G0 diagnostics with minute-level arrays."""
from transfer import *
def main():
 with np.load('runs/s20_codex/stable.npz') as f:
  ids=f['ids'];a=f['a'];h=f['hist'];T=f['T']
 g,first,last,p,tm=a.T
 with np.load('runs/sec_v5/base.npz') as z:
  q=z['q'][ids];x=z['x'];y=z['y'];aux=z['aux']
  for name,col in zip(['s','first','last','tm'],[g,first,last,tm]):assert np.array_equal(z[name][ids],col)
 w=q[:,None]+np.arange(-63,1)
 assert np.array_equal(h,np.concatenate([x[w,1:],y[w,1:3]],axis=2))
 j=w[:,-30:]
 assert np.array_equal(T,(y[j,:1]+y[j,3:]).mean(1))
 assert (np.ptp(x[w,0],1)<.1).all() and (np.ptp(x[j,1],1)<=50).all()
 assert (np.ptp(x[j[:,-5:],1],1)<=30).all() and (np.max(aux[j,2],1)<=100).all()
 assert (np.ptp(x[j,2],1)<=1).all() and (np.ptp(x[j,3],1)<=.5).all()
 # Independent weighted least squares via augmented QR/SVD rather than normal equations.
 X=x[j,1:].mean(1);ref=p==0
 targets=np.column_stack([y[j,1:3].mean(1),T.mean(1),np.ptp(T,1),T-T.mean(1,keepdims=True)])
 power=X[:,0]
 Z=np.column_stack([X,*[np.maximum(power-b,0) for b in np.percentile(power[ref],[20,40,60,80])],X[:,1:]*power[:,None]])
 _,k,n=np.unique(g[ref],return_inverse=True,return_counts=True);w=1/n[k]/len(n)
 mu=w@Z[ref];sd=np.sqrt(w@(Z[ref]-mu)**2)
 A=np.c_[np.ones(len(Z)),(Z-mu)/sd]
 v=np.sqrt(w)[:,None]
 B=np.linalg.lstsq(np.vstack([v*A[ref],np.sqrt(.0053)*np.eye(A.shape[1])[1:]]),np.vstack([targets[ref]*v,np.zeros((A.shape[1]-1,targets.shape[1]))]),rcond=None)[0]
 R=targets-A@B
 diff=np.max(abs(R-(targets-model(X,targets,ref,g))))
 assert diff<1e-7,diff
 # Independent direct membership by rectangular comparisons, including counts by phase.
 idx=np.flatnonzero(~ref);good=np.zeros(len(X),bool)
 for block in np.array_split(idx,100):
  match=(abs(X[block,None]-X[ref][None])<=limits).all(-1)
  good[block]=[len(set(g[ref][z]))>=3 for z in match]
 with (out/'noise.csv').open() as f:rows=list(csv.DictReader(f))
 with (out/'months.csv').open() as f:months=list(csv.DictReader(f))
 mo=tm.astype('datetime64[m]').astype('datetime64[M]')
 e=0;count=0
 for phase in (1,2):
  ok=good&(p==phase)
  assert ok.sum()==[259,51][phase-1]
  keep=[k for k in set(g[ok]) if (ok&(g==k)).sum()>=5]
  by=[R[ok&(g==k)] for k in keep]
  S=median([mad(b) for b in by]);V=mad(np.array([median(b) for b in by]))
  saved=np.array([[float(r[k]) for k in ['within_mad','between_mad']] for r in rows if int(r['phase'])==phase])
  e=max(e,abs(saved-np.stack([S,V],1)).max())
  for row in [r for r in months if int(r['phase'])==phase]:
   m=mo==np.datetime64(row['month'])
   assert (m&ok).sum()==int(row['supported'])
   d=[median(R[m&ok&(g==k)]) for k in keep if (m&ok&(g==k)).sum()>=3]
   assert len(d)==int(row['eligible_groups'])
   if len(d)<2:assert not row['Mean exhaust (C)']
   else:
    e=max(e,max(abs(median(d)-np.array(list(row.values())[5:],float))));count+=1
 assert e<1e-7 and count==3
 save('review','windows minute_indices design_difference summary_difference valid_months',[[len(T),len(np.unique(j)),diff,e,count]])
 print(len(T),diff,e,count,'verified')
if __name__=='__main__':main()

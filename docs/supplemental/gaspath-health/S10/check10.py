from review10 import *
from state10 import thermal
out=[]
for h in [32,96]:
 ids,ss,g,(tr,ca,te),Y,P,H=align(h)
 X=view(h)[1]
 for k,j in enumerate(ss):
  alt=X.copy();alt[:,65+j:]+=999
  assert np.allclose(phys(alt,j),P[:,k])
  for lag in [0,3,7,14]:
   assert np.array_equal(alt[:,64+j-lag-47:65+j-lag],X[:,64+j-lag-47:65+j-lag])
 b=thermal(ids,ss);orig=raw[ids,256:].copy()
 raw[ids,256:,4:6]+=100;raw[ids,256:,9:]+=100
 assert np.array_equal(b,thermal(ids,ss))
 raw[ids,256:]=orig
 for name in ['fit','state','continuation','extra']:
  f=np.load(R/f'{name}{h}.npz')
  assert np.array_equal(ids,f['ids']) and (ss==f['ss']).all()
  keys=[k for k in f.files if k not in ('sig','ids','ss')]
  assert all(f[k].shape==Y.shape and np.isfinite(f[k]).all() for k in keys)
  t=pd.read_csv(D/({'fit':'','state':'state_','continuation':'native_','extra':'extra_'}[name]+'scores.csv'))
  _,ix,cnt=np.unique(g[te],return_inverse=True,return_counts=True)
  wt=1/cnt[ix]/len(cnt)
  maxerr=0
  for k in keys:
   q=t[(t.seconds==h)&(t.period=='late')&(t.method==k)]
   assert len(q)==1
   ref=q[['speed','pressure','temp','trim']].to_numpy()
   r=wt@abs(Y[te]-f[k][te]).mean(1)
   maxerr=max(maxerr,abs(ref-r).max())
  assert maxerr<1e-8
  out.append([h,name,len(keys),len(ids),te.sum(),len(cnt),maxerr])
print(out)
pd.DataFrame(out,columns='seconds source predictions events testing runs max_diff'.split()).to_csv(D/'audit.csv',index=False)

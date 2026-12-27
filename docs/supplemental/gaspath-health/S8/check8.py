"""S8 replay unit checks. No fitting and no measurement of detection performance."""
from replay8 import *
rng=np.random.default_rng(42)
for h in (1,6,24):
 for j in trials(h)[::100]:
  t=np.arange(len(j))
  # Recompute the signed temperature perturbation from absolute thermocouples.
  original=T[j,0,None]+T[j,1:]
  for k in [0,1,4,8]:
   prof=np.clip((t-12)/(12*h),0,1)*(-2.)
   mask=np.ones(8) if k==0 else np.eye(8)[k-1]
   a=original+prof[:,None]*mask
   d=np.column_stack([a.mean(1),a-a.mean(1,keepdims=True)])-T[j]
   proj=np.r_[mask.mean(),mask-mask.mean()]
   assert np.allclose(d,prof[:,None]*proj,atol=1.e-9)
   for w in (6,36,144,288):
    d0=d.copy()
    d0[w:]-=d[:-w]
    z=(prof-np.clip((t-12-w)/(12*h),0,1)*(-2.))[:,None]*proj
    assert np.allclose(d0,z,atol=1.e-9)
 # Compare the vectorized per-channel confirmation and event merger to a sequential scan.
 a=rng.standard_normal((13,len(t),9))
 v=triple(a)
 for i in range(2,len(t)):
  r=a[:,i-2:i+1]
  assert (((r>0.6).all(1)|(r<-.6).all(1))==(abs(v[:,i])>.6)).all()
 A=(abs(v)>.6).any(2)
 assert np.array_equal(rising(A),np.stack([A[:,i]&~A[:,max(0,i-6):i].any(1) for i in range(len(t))],1))
print('Passed all duration, signed-channel and previous-reference checks')

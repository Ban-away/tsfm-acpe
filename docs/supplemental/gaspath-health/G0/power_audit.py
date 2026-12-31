"""Post hoc support diagnosis only. Never reads exhaust/speed/pressure targets."""
from transfer import *
def main():
 with np.load('runs/s20_codex/stable.npz') as d:
  a=d['a'];x=d['hist'][:,-30:,:3].mean(1)
 g,first,last,p,tm=a.T
 q=x[p==2]
 rows=[]
 for ph in [0,1]:
  v=x[p==ph];ids=g[p==ph]
  n=np.zeros((len(q),3),int)
  for i in np.unique(ids):
   z=v[ids==i]
   for l in range(0,len(q),128):
    idx=slice(l,l+128)
    ok=abs(q[idx,None]-z[None,:])<=limits
    n[idx,0]+=ok[:,:,0].any(1)
    n[idx,1]+=ok[:,:,1:].all(2).any(1)
    n[idx,2]+=ok.all(2).any(1)
  outside=(q[:,0]<v[:,0].min())|(q[:,0]>v[:,0].max())
  low=(q[:,0]<v[:,0].min()-200);high=(q[:,0]>v[:,0].max()+200)
  power,env,joint=(n>=3).T
  assert np.all(~joint|(power&env)) and joint.sum()==[51,4696][ph]
  assert np.all(~(low|high)|(n[:,0]==0))
  rows.append([ph,len(q),outside.sum(),low.sum(),high.sum(),(n[:,0]==0).sum(),power.sum(),env.sum(),(env&~power).sum(),(power&~env).sum(),(~power&~env).sum(),(power&env&~joint).sum(),joint.sum()])
 print(rows)
 save('domain','period windows outside_power_span far_below far_above zero_power_matches power_support environment_support power_only_lacking env_only_lacking both_lacking no_joint_despite_both joint',rows)
if __name__=='__main__':main()

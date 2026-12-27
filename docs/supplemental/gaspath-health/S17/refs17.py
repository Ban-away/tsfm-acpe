"""Additional early-reference stress test. Same robust common model, fixed local rules."""
from fine17 import windows
from step17 import *
def run():
 lock=guard('refs')
 js,_,vp=windows()
 early=I[te&(age>=301)&(age<minimum)&np.isin(s,gs)]
 parts={'long':jt,'early':early,'short':js}
 jc0=I[cal&(age>=301)];jt0=I[te&(age>=301)]
 parts['all']=jt0
 # Add one causal ramp trial at the earliest valid confirmation in each eligible segment.
 ids0=np.array([g[301] for g in blocks(te) if len(g)>=302])
 assert len(ids0)==len(np.unique(s[ids0]))
 grad,noise=gradient();slow=calibration(grad,.0025,.75)
 with np.load(R/'profile_transitionfine.npz') as file:
  z=np.zeros((n,2,8));z[file['idx']]=file['base']
  fast=calibration(z[:,0]/np.sqrt(z[:,1]+np.median(z[jc,1],0)),.0025,.75)
 b=hourly('none')
 loc=slow[2].copy()
 for j in [early,js]:
  v=calculate(b[j[:,None,None]+np.arange(-2,1)[:,None]-np.arange(24,-1,-1)*12])
  loc[j]=(flags(v[...,0,:]/np.hypot(v[...,1,:],noise),slow)!=0).any((1,2))
 local=loc|fast[2]
 a=np.zeros_like(b);a[11:]=smooth(model('pre','robust'))
 env=np.zeros((n,3));env[11:]=smooth(x[q,1:])
 history=np.array([288,216,144,72])
 # Prefer the longest lag with normalized boundary distance <=1; otherwise use nearest.
 dist=np.linalg.norm((env[:,None,:]-env[I[:,None]-history])/[100.,2.,.5],axis=2)
 select=np.where((dist<=1).any(1),(dist<=1).argmax(1),dist.argmin(1))
 policies={f'lag{h}':np.full(n,h*12) for h in [24,12,6]}
 policies['match']=history[select]
 policies['delayed']=np.where(age<minimum,144,288)
 # Baseline schedule is causal and remains constant per trial regardless of perturbation.
 rows=[];trial=[];diagnostic=[];seg=[];sensitivity=[]
 for name,w in policies.items():
  jj=I-w
  assert (s[jt0]==s[jj[jt0]]).all() and (s[jc0]==s[jj[jc0]]).all()
  delta=component(a-a[jj])
  for label,jcal in [('long',jc),('all',jc0)]:
   mu,width,alarm=calibration(delta,.005,1.5,jcal)
   joint=alarm|local
   for part,j in parts.items():
    rows.append([name,label,part,len(j)/12,len(set(s[j])),width.item(),alarm[jcal].mean(),eventrate(alarm,jcal),alarm[j].mean(),joint[j].mean(),eventrate(joint,j),len(set(s[j[alarm[j]]])),np.mean(w[j])/12,(w[j]==288).mean()])
   for sample,u in [('long',ids),('first',ids0)]:
    group0=s[u];j=u[:,None]+np.arange(-2,1)
    def ramp(offset):
     return np.clip(1+(offset[...,None]+np.arange(-11,1))/288,0,1).mean(-1)
    rise=ramp(j-u[:,None])-ramp(jj[j]-u[:,None])
    # Whole-section additive temperature changes cancel exactly in the local branches.
    for amp in [2,4]:
     signs=np.array([-1,1])
     c=(delta[j,0]-mu)[:,:,None]+rise[:,:,None]*amp*signs
     good=(c*signs>width).all(1)&~joint[u,None]
     trial.append([name,label,sample,amp,len(u),len(set(group0)),by(good,group0).mean(),joint[u].sum(),rise.mean()])
   if name=='lag24' and label=='long':
    for part,j in parts.items():
     if part=='all':continue
     for group_name,condition in [('triggered',alarm[j]),('others',~alarm[j])]:
      u=j[condition]
      if len(u)==0:continue
      ref=u-288
      diagnostic.append([part,group_name,len(u),len(set(s[u])),np.mean(age[ref]<72),np.median(age[ref])/12,np.mean(np.abs(env[u,0]-env[ref,0])>100),np.median(np.abs(env[u,0]-env[ref,0])),np.median(np.abs(env[u,1]-env[ref,1])),np.median(np.abs(env[u,2]-env[ref,2])),np.mean(dist[u,0]>1),np.median(abs(delta[u,0]))])
   if label=='long' and name in ('lag24','match','lag12'):
    for part,j in parts.items():
     counts=[]
     for g in np.unique(s[j]):
      k=j[s[j]!=g]
      counts.append(alarm[k].mean())
     sensitivity.append([name,part,alarm[j].mean(),min(counts),max(counts)])
   if name=='lag24' and label=='all':
    for u,v in [(1,6),(6,12),(12,24),(24,48),(48,96),(96,100000)]:
     j=jt0[(age[jt0]-288>=12*u)&(age[jt0]-288<12*v)]
     if len(j):seg.append([u,v,len(j)/12,len(set(s[j])),alarm[j].mean(),joint[j].mean(),np.median(abs(delta[j,0]))])
 save('references',rows,'rule calibration part hours runs cut cal_occ cal_per100 common_occ joint_occ joint_per100 common_runs lag_hours frac24')
 save('reference_ramp',trial,'rule calibration sample amplitude trials runs terminal background mean_fraction')
 save('reference_diagnosis',diagnostic,'part group points runs early6 median_age_hours power_gt100 power_abs temp_abs proxy_abs beyond common_abs')
 save('reference_age',seg,'lower_hours upper_hours hours runs common_occ joint_occ common_abs')
 save('reference_influence',sensitivity,'rule part common_occ omit_min omit_max')
 print('COMPLETE')
if __name__=='__main__':run()

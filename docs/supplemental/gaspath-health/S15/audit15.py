from dual15 import *
def verify():
 guard=(R/'audit.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
 a=direct('pre');b,h,e=residuals(a)
 num=0;worst=0.
 # Recompute raw, injected trajectories from the very beginning of each segment.
 for m in np.linspace(0,len(ids)-1,7,dtype=int):
  end=ids[m];start=end-age[end]
  for prior in profiles:
   for c in [0,1,4,8]:
    amp=2 if c in [0,4] else -4
    j=c*2+int(amp<0)
    z=a[start:end+1].copy()
    if prior=='existing':z+=abs(amp)*vec[j]
    else:
     t=np.arange(-len(z)+1,1);p=float(prior)
     z+=abs(amp)*vec[j]*(np.interp(t,[-576,-301,-288,0],[0,p,p,1]))[:,None]
    init=z[:24].mean(0);state=init.copy()
    for r in z[24:-3]:state=state*(1-alpha)+alpha*r
    for pos,u in enumerate(range(len(z)-3,len(z))):
     def avg0(k):return z[u-k-11:u-k+1].mean(0)
     baselines=[0,init,avg0(288),avg0(576),state,init+np.clip(state-init,-.5,.5)]
     for mode,val in zip(modes,baselines):
      pred=b[ix[m,pos]]-ref(mode,b,h,e,ix[m,pos])
      inc=injected(mode,prior,abs(amp),e)
      diff=abs(pred+(inc[m] if inc.ndim==4 else inc)[j,pos]-(avg0(0)-val)).max()
      worst=max(worst,diff);num+=1
     state=state*(1-alpha)+alpha*z[u]
 assert worst<1.e-8
 print('verified',num,worst)
 save15('audit',[[num,worst<1e-8,len(set(s[jc])),len(set(s[jt])),len(ids),len(jc),len(jt)]],'vector_checks within_tolerance cal_runs late_runs trials cal_points late_points')
if __name__=='__main__':verify()

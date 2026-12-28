"""Bridge S21 and S24 without refitting. All quantiles use only calibration data."""
from timing25 import *
from slow24 import build,S
from split24 import section
from monitor22 import quantile
def main():
 lock=open(R/'threshold.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 a,j,previous,e,weights=build()
 w=weights['bounded'];g=a['grp'][j];f=a['period'][j];age=a['step'][j]
 r=e[j]-np.einsum('ij,ijk->ik',w,e[previous])
 tr=np.load(S/'trials.npz');spec=tr['a']
 take=np.flatnonzero(spec[:,2]==72)
 ii=np.array([np.flatnonzero(tr['k']==s) for s in take])
 pos=np.searchsorted(j,tr['j'][ii]);sg=spec[take,3]
 assert np.array_equal(j[pos],tr['j'][ii]) and np.all(f[pos]==2)
 loc=np.column_stack([pos[:,0]-1,pos]);assert (np.diff(loc)==1).all() and (g[loc]==sg[:,None]).all()
 p=tr['p'][ii]
 gain=np.pad(p[:,:,-1]-np.einsum('ijk,ijk->ij',p[:,:,:-1],w[pos]),((0,0),(1,0)))
 assert np.min(gain[:,145:289])>=.79999
 items=[];contribution=[];review=[]
 for center in ['mean','median']:
  z=np.zeros((len(j),9));z[1:]=section(r,center)
  sim={sign:section(r[loc]+sign*2*gain[:,:,None],center)[:,144:288] for sign in (-1,1)}
  assert np.allclose(z[pos[:,144:288],1:],sim[1][:,:,1:])
  for start,wt,mode in [(49,'point','solo'),(51,'point','solo'),(51,'empirical','solo'),(51,'segment','solo'),(51,'segment','split'),(51,'segment','joint')]:
   valid=age>=start;c=valid&(f==1);b=valid&(f==2)
   u=abs(z[c]);gc=g[c]
   if mode=='solo':
    cut=np.quantile(u[:,0],.99,method='higher') if wt=='point' else quantile(u[:,0],gc,.99)
    if wt=='empirical':cut=quantile(u[:,0],np.zeros_like(gc),.99)
    cuts=np.r_[cut,np.full(8,np.inf)]
   else:
    scales=np.array([quantile(x,gc,.90) for x in u.T])
    if mode=='split':
     cuts=scales*quantile((u[:,1:]/scales[1:]).max(1),gc,.995)
     cuts[0]=quantile(u[:,0],gc,.995)
    else:
     cuts=scales*quantile((u/scales).max(1),gc,.99)
     flag=(u>cuts).any(1)
     for k in range(9):
      rate=by(u[:,k]>cuts[k],gc)
      contribution.append([center,k,cuts[k],sum(u[:,k]>cuts[k]),sum(rate>0),rate.mean(),np.quantile(u[:,k],.99,method='higher'),np.quantile(abs(z[b,k]),.99,method='higher')])
     rates=by(flag,gc)
     review.append([center,sum(flag),sum(rates>0),rates.max()/rates.sum(),(u[:,0]>cuts[0]).sum(),((u[:,1:]>cuts[1:]).any(1)).sum()])
   fire=(abs(z)>cuts).any(1)
   ok=[]
   for sign,t in sim.items():
    event=(sign*t[:,:,0]>cuts[0])&((abs(t)>cuts).sum(-1)==1)&~fire[pos[:,144:288]]
    ok.append(event.mean(1))
   result=by(np.mean(ok,0),sg).mean()
   items.append([center,start,wt,mode,int(c.sum()),cuts[0],fire[c].mean(),by(fire[c],gc).mean(),by(fire[b],g[b]).mean(),result])
   if start==49 and center=='mean':
    assert abs(cuts[0]-1.272136266)<1e-5 and abs(result-.701023582)<1e-6
   if mode=='split' and center=='mean':assert abs(result-.53004557)<1e-7
   if mode=='joint' and center=='median':assert abs(result)<1e-8 and abs(cuts[0]-4.56989366)<1e-6
 write('bridge',items,'center minimum_step weights rule endpoints common_cut pooled_calibration balanced_calibration background plateau')
 write('components',contribution,'center probe joint_cut exceeded affected_groups balanced_calibration pooled_p99_calibration pooled_p99_late')
 write('tails',review,'center joint_exceedances affected_groups largest_group_share common_exceedances local_exceedances')
 print('complete')
if __name__=='__main__':main()

"""Descriptive return-to-condition check. No alarm rule is refitted."""
from timing25 import *
from slow24 import build
from split24 import section
from monitor22 import quantile
def main():
 lock=open(R/'return.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 a,j,previous,e,weights=build()
 w=weights['bounded'];grp=a['grp'];g=grp[j];f=a['period'][j];age=a['step'][j]
 r=e[j]-np.einsum('ij,ijk->ik',w,e[previous])
 z=np.zeros((len(j),9));z[1:]=section(r,'median')
 c=(age>=51)&(f==1);u=abs(z[c]);gc=g[c]
 scale=np.array([quantile(x,gc,.90) for x in u.T])
 cuts=scale*quantile((u/scale).max(1),gc,.99)
 hit=(abs(z)>cuts).any(1)
 assert sum(c&hit)==52
 x=a['dist'];temp=a['temp'];delta=temp-np.median(temp,1,keepdims=True)
 refs=j[:,None]-age[:,None]+np.arange(48)
 assert np.all(refs<j[:,None]) and np.all(grp[refs]==g[:,None])
 near=np.sort(np.linalg.norm(x[j,None]-x[refs],axis=2),axis=1)[:,2]<=1
 paired=near&np.roll(near,1)
 flag=np.flatnonzero(c&hit)
 episodes=np.split(flag,np.flatnonzero((np.diff(flag)!=1)|(np.diff(g[flag])!=0))+1)
 dev=delta[j]-np.median(delta[refs],axis=1)
 summaries=[];strata=[];training=[]
 # Subsequent data are used for explanation only. Do not feed them into a score.
 for rule,same in [('three_condition',paired),('power_only',None)]:
  if same is None:
   m=np.sort(abs(x[j,0,None]-x[refs,0]),axis=1)[:,2]<=1
   same=m&np.roll(m,1)
  for tag,sel in [('cal',c),('late',(f==2)&(age>=51))]:
   for k in (0,1):
    b=sel&(same==k)
    strata.append([tag,rule,k,sum(b),len(set(g[b])),sum(b&hit),np.mean(hit[b]),np.median(abs(dev[b,2]))])
  changes=[]
  for group in episodes:
   after=np.flatnonzero((g==g[group[0]])&(np.arange(len(g))>group[-1])&same)
   if not len(after):continue
   during=np.median(dev[group],0);back=dev[after[0]]
   changes.append([g[group[0]],after[0],abs(during[2]),abs(back[2]),abs(during).mean(),abs(back).mean()])
  summary=[rule,len(episodes),len(changes),len(set(i[0] for i in changes)),len(set(i[1] for i in changes))]
  if changes:summary+=list(np.median(changes,axis=0)[2:])
  else:summary+=['NA']*4
  summaries.append(summary)
 # Search for independent support only in the prior fit period.
 profile=[]
 # Match each calibration condition AND its first-day baseline in the same older segment.
 rr=refs[flag]
 ix=np.linalg.norm(x[rr]-np.median(x[rr],axis=1,keepdims=True),axis=2).argmin(1)
 baseline=rr[np.arange(len(rr)),ix]
 observed=delta[j[flag]]-delta[baseline]
 for rad in [1.,2.]:
  counts=[]; contrasts=[]
  for q in np.unique(grp[a['period']==0]):
   ix=np.flatnonzero(grp==q)
   d=np.linalg.norm(x[j[flag],None]-x[ix],axis=2)
   counts.append((d<=rad).sum(1)>=3)
   d0=np.linalg.norm(x[baseline,None]-x[ix],axis=2)
   changes=np.full((len(flag),8),np.nan)
   for k in np.flatnonzero(((d<=rad).sum(1)>=3)&((d0<=rad).sum(1)>=3)):
    i=np.argsort(d[k],kind='stable')[:3];o=np.argsort(d0[k],kind='stable')[:3]
    if np.intersect1d(i,o).size:continue
    changes[k]=np.median(delta[ix[i]],0)-np.median(delta[ix[o]],0)
   contrasts.append(changes)
  n=np.sum(counts,0)
  z=np.stack(contrasts,0)
  counts=np.isfinite(z[:,:,0]).sum(0)
  for cutoff in [1,3]:
   good=counts>=cutoff
   for k in range(8):
    results=['NA']*5
    if good.any():
     expected=np.nanmedian(z[:,good,k],0);target=observed[good,k]
     results=[np.median(target),np.median(expected),np.mean(expected*target>0),np.median(abs(target)),np.median(abs(target-expected))]
    profile.append([rad,cutoff,k+1,len(flag),sum(good),len(set(g[flag[good]])),*results])
  training.append([rad,len(n),n.min(),np.median(n),n.max(),sum(n>0),sum(n>=3)])
 write('return_check',summaries,'rule episodes returns returning_groups distinct_returns before_probe3 after_probe3 before_average after_average')
 write('support_strata',strata,'cohort rule comparable points groups flagged pooled_fraction median_abs3')
 write('prior_coverage',training,'radius points minimum_groups median_groups maximum_groups one_or_more three_or_more')
 write('prior_response',profile,'radius minimum_groups probe candidates matched affected_groups observed predicted same_direction median_abs unaccounted_abs')
 print('complete')
if __name__=='__main__':main()

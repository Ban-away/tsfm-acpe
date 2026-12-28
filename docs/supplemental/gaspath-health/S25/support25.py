"""Inspect the two calibration segments without changing their membership."""
from timing25 import *
from slow24 import build
from split24 import section
from monitor22 import quantile
def main():
 lock=open(R/'support.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 a,j,previous,e,weights=build()
 w=weights['bounded'];grp=a['grp'];g=grp[j];f=a['period'][j];age=a['step'][j]
 r=e[j]-np.einsum('ij,ijk->ik',w,e[previous])
 z=np.zeros((len(j),9));z[1:]=section(r,'median')
 c=(age>=51)&(f==1);u=abs(z[c]);gc=g[c]
 scale=np.array([quantile(x,gc,.90) for x in u.T])
 cuts=scale*quantile((u/scale).max(1),gc,.99)
 hit=c&(abs(z)>cuts).any(1)
 assert hit.sum()==52 and (abs(z[hit,3])>cuts[3]).all()
 raw=a['temp'];delta=raw-np.median(raw,axis=1,keepdims=True)
 ref=j[:,None]-age[:,None]+np.arange(48)
 assert np.all(ref<j[:,None]) and np.all(grp[ref]==g[:,None])
 dist=np.sqrt(np.sum((a['dist'][j,None]-a['dist'][ref])**2,axis=-1))
 near=np.sort(dist,axis=1)[:,2]<=1
 paired=near&np.roll(near,1)
 driver=a['Z'];P=driver[j,0]
 out=[];audit=[];rows=[]
 same=np.isin(g,np.unique(g[hit]))
 gap=delta[j]-np.median(delta[ref],axis=1)
 for name,b in [('all',c),('flag',hit),('other_same',c&same&~hit),('other_segments',c&~same),('late',(f==2)&(age>=51))]:
  out.append([name,sum(b),len(set(g[b])),np.mean(paired[b]),np.mean(a['move'][j[b]]),np.median(abs(P[b]-np.median(driver[ref[b],0],axis=1))),np.median(abs(driver[j[b],1]-np.median(driver[ref[b],1],axis=1))),np.median(gap[b,2]),np.median(abs(gap[b,2])),np.mean(z[b,3]>0)])
  for k in range(8):
   rows.append([name,k+1,np.median(gap[b,k]),np.median(abs(gap[b,k])),np.median(abs(z[b,k+1])),np.quantile(abs(z[b,k+1]),.95)])
 for k in range(9):
  keep=np.ones(9,dtype=bool);keep[k]=False
  peak=(u[:,keep]/scale[keep]).max(1)
  q=quantile(peak,gc,.99)
  audit.append([k,q,scale[0]*q if k else 0,((peak>q)).sum()])
 write('support',out,'cohort points groups comparable moving power_departure inlet_departure probe3_signed probe3_abs probe3_positive')
 write('profile',rows,'cohort probe raw_shift median_abs_shift median_score p95_score')
 write('leave_score',audit,'omitted joint_factor common_threshold total_exceeded')
 print('complete')
if __name__=='__main__':main()

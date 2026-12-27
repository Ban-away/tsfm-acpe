"""Remove each calibration run, re-estimate all centers, scales and dual cutoffs."""
from dual15 import *
def budget0(a,l):
 z=np.sort(a)[::-1]
 for k in range(len(l)//200,-1,-1):
  cut=z[k]
  if events(l[a>cut])*1200<=len(l)*1.5:return cut
 raise ValueError()
def evaluate(k):
 b=smooth(direct(k));b=np.vstack([np.zeros((11,8)),b])
 d=np.stack([center(b-np.roll(b,lag,0)) for lag in (288,576)],1)
 # Triple minima and maxima commute with per-channel centering and positive rescaling.
 w=np.lib.stride_tricks.sliding_window_view(d,3,axis=0)
 lo=np.pad(w.min(-1),((2,0),(0,0),(0,0)))
 hi=np.pad(w.max(-1),((2,0),(0,0),(0,0)))
 result=[]
 for drop in [None,*np.unique(s[jc])]:
  l=jc if drop is None else jc[s[jc]!=drop]
  v=d[l];mu=np.median(v,0);sig=1.4826*np.median(abs(v-mu),0)
  score=np.maximum(lo[l]-mu,mu-hi[l])/sig
  cut=[]
  for r in range(2):
   z=score[:,r]
   cut.append([budget0(z[:,0],l)]+[budget0(z[:,1:].max(1),l)]*8)
  u=(score/np.array(cut)).max(1)
  factor=np.array([budget0(u[:,0],l)]+[budget0(u[:,1:].max(1),l)]*8)
  scale=sig*np.array(cut)*factor
  # Preserve operation order for values exactly on an empirical quantile.
  def alarm(j):return (np.maximum(lo[j]-mu,mu-hi[j])/sig/np.array(cut)>factor).any((1,2))
  assert np.array_equal(alarm(l),(u>factor).any(1))
  assert alarm(l).mean()<=.01 and events(l[alarm(l)])*1200<=3*len(l)
  bg=alarm(jt)
  rates=[]
  for prior in profiles[:3]:
   factors=np.stack([effect(mode,prior,None) for mode in ['lag24','lag48']],-1)
   z=d[ix].copy()
   for amp in [2,4]:
    outcomes=[]
    for polarity in [1,-1]:
     c=z.copy();c[:,:,:,0]+=factors*amp*polarity
     pos=(c>mu+scale).all(1).any(1);neg=(c<mu-scale).all(1).any(1)
     ok=(pos if polarity>0 else neg)[:,0]&((pos.sum(1)+neg.sum(1))==1)&~alarm(ids)
     outcomes.append(avg@ok)
    rates.append(np.mean(outcomes))
  result.append([bg.mean(),events(jt[bg])*1200/len(jt),*rates])
 out=np.array(result)
 old=pd.read_csv(D/'dual_detection.csv')
 original=old[(old.model==k)&(old['mode']=='dual')&(old.target=='common')].rate.values
 assert np.max(abs(out[0,2:]-original))<1e-7
 print('verified',k)
 return out
if __name__=='__main__':
 guard=(R/'loo.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
 rows=[];pre=None
 for k in ['pre','shortOnly','raw','rand1','rand2','rand3']:
  a=evaluate(k)
  if pre is None:pre=a
  for i,name in enumerate(['occupancy','per100','new2','new4','half2','half4','plateau2','plateau4']):
   u=a[1:,i];diff=pre[1:,i]-u
   rows.append([k,name,a[0,i],u.min(),np.median(u),u.max(),diff.min(),diff.max(),(diff>1e-9).sum(),(diff< -1e-9).sum()])
 save15('stability',rows,'model metric original low median high pre_minus_low pre_minus_high pre_higher pre_lower')
 print('COMPLETE')

"""Repeat counts on all overlapping centers and check whether gas-supply deviations persist."""
from sample41 import *
from matched37 import minute
def main():
 m,q=minute();g=m.segment.to_numpy();valid=m.usable.to_numpy()
 k=int(np.load('runs/s18_codex/focused_seconds.npz')['anchor']);x=np.load(R/'extra_min.npz')['x']
 a=np.stack([q(6),q(155),(q(90)+q(94))/2,q(66),q(86),q(60)*1e3,q(262),sum(q(i)/8 for i in probes),500*(x[:,0]+x[:,1]),500*(x[:,2]+x[:,3])],axis=1)
 idx=np.flatnonzero(valid);idx=idx[(idx>=3)&(idx+2<len(g))]
 idx=idx[valid[idx-3]&valid[idx+2]&(g[idx-3]==g[idx])&(g[idx+2]==g[idx])&(g[idx]!=g[k])]
 def ref(i):return (a[i-3]+a[i-2])/2
 def delta(i,n=0):return (a[i+1+n]+a[i+2+n])/2-ref(i)
 def mask(i):
  s=a[i[:,None]+np.arange(-3,3),0]
  return (s.min(1)>0)&(np.ptp(s,axis=1)<1.e-6)&(abs(delta(i)[:,1:4])<[50,1,.5]).all(1)
 idx=idx[mask(idx)]
 # Select one maximum per 10-row block, keeping the earliest tied position.
 df=pd.DataFrame(dict(pos=idx,block=idx//10,strength=abs(delta(idx)[:,4])))
 j=idx[df.groupby('block',sort=True).strength.idxmax().to_numpy()]
 use=[]
 for i in j:
  if not use or i-use[-1]>=6:use.append(i)
 j=np.array(use)
 rows=[];later=[]
 for tag,arr in [('all',idx),('disjoint',j),('case',np.array([k]))]:
  for lower in (0,50,100):
   sel=arr[abs(delta(arr)[:,4])>=lower];v=delta(sel);size=abs(v[:,4])
   big=(abs(v[:,5])>=15)&(abs(v[:,7])>=10)
   rows.append([tag,lower,len(sel),len(np.unique(g[sel])),sum(big),sum(abs(v[:,5])>=15),sum(abs(v[:,7])>=10),sum(v[:,4]<0),np.median(abs(v[:,5])),np.median(abs(v[:,7])),max(abs(v[:,5])),max(abs(v[:,7]))])
   if tag=='all' or lower!=100:continue
   for t in (0,10,30):
    i=sel[sel+t+2<len(g)];i=i[valid[i+t+2]&(g[i+t+2]==g[i])]
    for mode in ['continuous','given_fixed']:
     it=i
     if mode=='given_fixed':
      z=a[i[:,None]+np.arange(-3,t+3),0];it=i[np.ptp(z,axis=1)<1e-6]
     if not len(it):continue
     y=delta(it,t);direction=np.sign(delta(it)[:,4]);f=direction*y[:,4]
     w=direction[:,None]*y[:,[5,6,7]]
     later.append([tag,t,mode,len(it),len(np.unique(g[it])),np.median(f),sum(f>=50),sum(f>=100),np.median(abs(y[:,1])),*np.median(w,0),sum((w[:,0]>=15)&(w[:,2]>=10))])
 save('allcenters',rows,'sample minimum windows groups both large_P large_T negative med_P med_T max_P max_T')
 save('later',later,'sample minutes criterion windows groups median_F retained50 retained100 power_abs P N T both')
if __name__=='__main__':main()

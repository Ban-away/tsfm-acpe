"""Verify the exact within-bin covariance contribution to the quadratic correction."""
from base43 import *
from matched37 import minute
from score42 import watch
def main():
 d=data();o=old();m,V=minute();g=d['g'];p=d['p'];coef=o['coef'];test=p==2
 n=len(o['x']);t=m.index.values.astype('datetime64[s]').astype(int)
 ends=np.load('runs/s26_codex/aligned.npz')['end'];a=np.searchsorted(t,ends-1800)
 j=a[:,None]+np.arange(30);assert np.all(t[j]==ends[:,None]+60*np.arange(-30,0))
 z=np.c_[V(155),(V(90)+V(94))/2,V(66)][j].reshape(-1,10,3)/[1000,10,1]-[5,2.5,100]
 avg=z.mean(1);v=z-avg[:,None]
 pairs=[(j,k) for j in range(3) for k in range(j,3)]
 def C(V):return np.stack([V[...,j]*V[...,k] for j,k in pairs],-1)
 diff=(C(z).mean(1)-C(avg))@coef[3:];direct=C(v).mean(1)@coef[3:]
 mx=abs(diff-direct).max();assert mx<1.e-9
 a=np.flatnonzero(np.load('runs/s38_codex/sample.npz')['i']==0)*3
 anchors=np.stack([diff[j:j+36].mean(0) for j in a])
 fwd=(o['ix']+1)*3
 past=anchors[o['g']][:,None,:]-diff[fwd[:,None]+np.arange(-6,0)]
 future=anchors[o['g']][:,None,:]-diff[fwd[:,None]+np.arange(36)]
 future=future.reshape(-1,6,6,3).mean(2)[:,[0,2,5]]
 current=past[:,-3:].mean(1);prev=past[:,:3].mean(1)
 b=watch(d)[0]
 x=d['x'][:n];w=x[:,-3:].mean(1);oldw=x[:,-6:-3].mean(1)
 def state(a,b0):
  y=a[:,[0,2]];z=b0[:,[0,2]]
  return ((y>b)&(z>b))|((y< -b)&(z< -b))
 f=state(w,oldw);new=state(w+current,oldw+prev)
 assert np.array_equal(f.any(1),watch(d)[1][:n])
 rows=[]
 for what,mask in [('all',test),('moving',test&d['move']),('quiet',test&~d['move']),('cal',p==1)]:
  idx=mask[:n];G=g[:n][idx]
  for m0,q in [('latest',current),('hour1',future[:,0]),('hour3',future[:,1]),('hour6',future[:,2])]:
   z=abs(q[idx]);rows.append([what,m0,len(z),len(set(G)),*mean(z,G).mean(0),*np.quantile(z,.99,axis=0),*z.max(0),mx])
 table('order',rows,'subset location points groups T N P q99_T q99_N q99_P max_T max_N max_P algebra')
 rows=[]
 for what,mask in [('all',test),('moving',test&d['move']),('quiet',test&~d['move']),('cal',p==1)]:
  sel=mask[:n]
  for j,c in enumerate(['T','P','either']):
   z=f[sel].any(1) if j==2 else f[sel,j];r=new[sel].any(1) if j==2 else new[sel,j]
   rows.append([what,c,sum(sel),sum(z),sum(r),sum(z&~r),sum(~z&r)])
 table('order_call',rows,'subset channel points original alternate lost added')
 # Secondary check: same fitting coefficients, rerun the two-stage calibration on the 17 segments only.
 alt={**d,'x':d['x'].copy(),'y':d['y'].copy()}
 alt['x'][:n,-6:]+=past;alt['y'][:n]+=future
 fpad=watch(d)[1];out=[]
 for name,v0 in [('original',d),('alternate',alt)]:
  limits,flags,h,cost=watch(v0);q=flags&test
  out.append([name,*limits,cost,sum(flags&(p==1)),sum(q),sum(q&~(test&fpad)),sum((test&fpad)&~q),sum(h(v0['y'])[q,-1])])
 table('order_calibration',out,'order T P equal_budget calibration confirmed added lost endpoint')
if __name__=='__main__':main()

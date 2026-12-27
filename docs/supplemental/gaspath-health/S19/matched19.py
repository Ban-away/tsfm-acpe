from common19 import *
from scipy.optimize import linear_sum_assignment
def run():
 v,a,i,t,sc,y=data(96);g=a[:,1]
 h,peak,d=timing(v,96)
 base=v[:,55:64].mean(1)
 b=base[:,10:];ctx=np.c_[base[:,1],base[:,4:6].mean(1),base[:,6],a[:,3]]
 names=np.load(R/'set96.npz')['cols'][10:]
 rows=[];balance=[]
 for mode,limits in [('tight',[200,2,.5,100]),('loose',[500,4,1,200])]:
  for part in [0,1]:
   l=np.flatnonzero(a[:,2]==part);r=np.flatnonzero(a[:,2]==2)
   u=abs(ctx[l,None]-ctx[None,r])/limits
   allowed=(np.max(u,axis=2)<=1)&(a[l,None,3]*a[None,r,3]>0)
   cost=np.where(allowed,(u**2).sum(2),1.e6)
   x0,y0=linear_sum_assignment(cost)
   valid=allowed[x0,y0];x=l[x0[valid]];y=r[y0[valid]]
   assert len(set(x))==len(x)==len(set(y))
   if not len(x):continue
   balance.append([mode,part,len(x),len(set(g[x])),len(set(g[y])),*np.median(abs(ctx[x]-ctx[y]),axis=0)])
   for j,name in enumerate(names):
    others=np.arange(8)!=j
    gap=h[:,3+j]-np.nanmedian(h[:,3:][:,others],axis=1)
    gap[(np.isfinite(h[:,3:][:,others]).sum(1)<5)]=np.nan
    level=b[:,j]-np.median(b[:,others],axis=1)
    for k,f in [('level',level),('absolute',abs(level)),('lag',gap)]:
     u=f[x];w=f[y];m=np.isfinite(u)&np.isfinite(w)
     if not m.any():continue
     rows.append([mode,part,int(name),k,m.sum(),np.median(u[m]),np.median(w[m]),np.median(w[m]-u[m]),sum(w[m]>u[m]),sum(w[m]<u[m])])
 write('balance',balance,'scope earlier pairs earlier_segments later_segments power inlet proxy command_change')
 write('matched',rows,'scope earlier channel measure pairs initial later paired_difference higher lower')
 print('COMPLETE')
if __name__=='__main__':run()

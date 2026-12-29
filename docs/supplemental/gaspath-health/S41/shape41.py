from sample41 import *
from matched37 import minute
import base40 as o
def main():
 d=o.data();m,q=minute();valid=m.usable.to_numpy();g=m.segment.to_numpy()
 k=int(np.load('runs/s18_codex/focused_seconds.npz')['anchor']);j=np.flatnonzero(valid&(g==g[k]));u=j[0]
 assert np.all(np.diff(j)==1) and len(j)>k-u+180
 b=np.load(R/'extra_min.npz')['x']
 x=np.stack([q(6),q(155),(q(90)+q(94))/2,q(66),q(86),500*(b[:,0]+b[:,1]),500*(b[:,2]+b[:,3]),q(60)*1e3,q(262),sum(q(i)/8 for i in probes),q(487),q(262)/np.sqrt(((q(90)+q(94))/2+273.15)/288.15)],axis=1)
 assert np.isfinite(x[j]).all()
 keys=['early','rise','plateau','after','late']
 starts=[u+30,u+180,k-60,k+30,k+120]
 w=np.array(starts)[:,None]+np.arange(30)
 assert (g[w]==g[k]).all() and valid[w].all()
 v=x[w].mean(1)
 def corr(v):
  z=v[:,1:4]/[1000,10,1]-[5,2.5,100]
  a=np.column_stack([z]+[z[:,i]*z[:,j] for i in range(3) for j in range(i,3)])
  return v[:,[9,11,7]]-a@d['coefs']
 y=corr(v)
 rows=[]
 for l,r in [(0,1),(1,2),(2,3),(0,3),(0,4),(3,4)]:
  phase=x[starts[l]:starts[r]+30]
  rows.append([keys[l],keys[r],*list(v[r,:11]-v[l,:11]),*list(y[r]-y[l]),np.ptp(phase[:,0]),np.ptp(phase[:,1])])
 save('phases',rows,'left right given power inlet ambient fuel upstream downstream pressure shaft temperature guide corr_T corr_N corr_P given_span power_span')
 # Six adjacent half hours, no redefinition of the early / late levels.
 a=x[u+30:u+210].reshape(6,30,-1).mean(1);r=corr(a)
 rows=[]
 for name,z in zip(['T','N','P','F'],[r[:,0],r[:,1],r[:,2],a[:,4]]):
  rows.append([name,z[-1]-z[0],np.diff(z).max(),np.diff(z).min(),sum(np.diff(z)>0)])
 save('rise',rows,'channel change largest smallest increasing')
 h=np.flatnonzero(valid);h=h[h+179<len(g)]
 h=h[(g[h]!=g[k])&valid[h+179]&(g[h+179]==g[h])]
 assert (m.index.values[h+179]-m.index.values[h]==np.timedelta64(179,'m')).all()
 def mean(z):
  w=np.r_[0,np.cumsum(np.where(valid,z,0.))]
  return (w[30:]-w[:-30])/30
 left=np.stack([mean(z) for z in x.T[:10]],axis=1)
 v0=left[h];dv=left[h+150]-v0
 assert np.isfinite(dv).all()
 same=(abs(dv[:,1:4])<[50,1,.5]).all(1)
 c=pd.Series(x[:,0]).rolling(180);stable=(c.min().values[h+179]>0)&((c.max()-c.min()).values[h+179]<1e-6)
 rows=[]
 for name,flag in [('constant',same&stable),('endpoints',same)]:
  for near,sub in [('all',flag),('local',flag&(abs(v0[:,1:4]-v[0,1:4])<[500,3,.5]).all(1))]:
   if not sub.any():continue
   a1=dv[sub];gg=g[h[sub]]
   high=(abs(a1[:,9])>=10)&(abs(a1[:,7])>=15)&(a1[:,9]*a1[:,7]>0)
   rows.append([name,near,len(a1),len(set(gg)),high.sum(),len(set(gg[high])),sum(high&(a1[:,9]>0)),max(abs(a1[:,9])),max(abs(a1[:,7]))])
 save('slow',rows,'criterion range centers groups simultaneous affected up max_T max_P')
 # Count close and same-direction short history contrasts, without thinning.
 i=np.flatnonzero(valid);i=i[(i>=3)&(i+2<len(g))]
 i=i[(g[i]!=g[k])&(g[i-3]==g[i])&(g[i+2]==g[i])&valid[i-3]&valid[i+2]]
 pre=lambda p:(x[p-3,:10]+x[p-2,:10])/2
 before=pre(i);d1=(x[i+1,:10]+x[i+2,:10])/2-before
 giv=x[i[:,None]+np.arange(-3,3),0]
 mask=(np.ptp(giv,axis=1)<1.e-6)&(giv.min(1)>0)&(abs(d1[:,1:4])<[50,1,.5]).all(1)
 rows=[]
 for tag,filt in [('all',mask),('near',mask&(abs(before[:,1:4]-pre(k)[1:4])<[500,3,.5]).all(1))]:
  for name,sel in [('any',filt),('decrease50',filt&(d1[:,4]<=-50)),('decrease100',filt&(d1[:,4]<=-100))]:
   gg=g[i[sel]]
   rows.append([tag,name,len(gg),len(set(gg)),np.max(abs(d1[sel,7])) if len(gg) else None,np.max(abs(d1[sel,9])) if len(gg) else None])
 save('match',rows,'range direction windows groups max_P max_T')
if __name__=='__main__':main()

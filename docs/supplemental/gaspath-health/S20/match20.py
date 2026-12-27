from base20 import *
from scipy.spatial import cKDTree
def shortlist(a,z,n=5,factor=1):
 g=a[:,0];ix=np.flatnonzero(a[:,3]>0);w=z[:,:n]/limits[:n]
 ans=np.full((len(ix),len(np.unique(g))),-1,dtype='int32')
 for k,id0 in enumerate(np.unique(g)):
  src=np.flatnonzero(g==id0);ii=np.flatnonzero(a[ix,1]>a[src,2].max())
  if not len(ii):continue
  tree=cKDTree(w[src]);matches=tree.query_ball_point(w[ix[ii]],factor+1e-10,p=np.inf,return_sorted=True)
  for i,q0 in zip(ii,matches):
   if len(q0):
    r=src[q0];d=abs(z[r,:n]-z[ix[i],:n])/limits[:n]
    ok=(d<=factor).all(1)
    if ok.any():ans[i,k]=r[ok][np.argmin((d[ok]**2).sum(1))]
 valid=ans>=0
 rr,cc=np.where(valid);u=ans[rr,cc]
 assert (a[u,2]<a[ix[rr],1]).all() and (g[u]!=g[ix[rr]]).all()
 dist=np.full(ans.shape,np.inf)
 dist[rr,cc]=np.linalg.norm((z[u,:n]-z[ix[rr],:n])/limits[:n],axis=1)
 order=np.argsort(dist,axis=1,kind='stable')[:,:valid.sum(1).max()]
 return ix,np.take_along_axis(ans,order,axis=1),np.take_along_axis(dist,order,axis=1)
def main():
 lock=guard('match')
 a,h,T=load();z=h[:,-30:].mean(1);J=loc(T);rows=[];bias=[]
 for n,f in [(5,1),(3,1),(5,2)]:
  j,r,d=shortlist(a,z,n,f)
  cache(f'top{n}_{f}',j=j,r=r,d=d)
  for k in (1,3):
   take=(a[j,3]==2);subsets={}
   for which in ['fit','cal','static','past']:
    ok=(r>=0)&dict(fit=a[r,3]==0,cal=a[r,3]==1,static=a[r,3]<2,past=True)[which]
    subsets[which]=(np.where(ok,d,np.inf).argsort(1,kind='stable')[:,:k],ok.sum(1)>=k)
   for label,terms in [('old_recent',['fit','cal']),('fixed_rolling',['static','past'])]:
    m=take&subsets[terms[0]][1]&subsets[terms[1]][1]
    if not m.any():continue
    ix=j[m];g=a[ix,0];est=[]
    for term in terms:
     ref=np.take_along_axis(r[m],subsets[term][0][m],axis=1)
     assert (ref>=0).all()
     delta=J[ix]-np.median(J[ref],1)
     est.append(delta)
     age=np.median(a[ix,None,4]-a[ref,4],1)/1440
     rows.append([n,f,k,label,term,len(ix),len(set(g)),np.median(age),by(abs(T[ix].mean(1)-np.median(T[ref].mean(2),1)),g).mean(),by(abs(delta),g).mean()])
    for l,name in enumerate(names):
     x1,x2=[by(v[:,l],g) for v in est]
     bias.append([n,f,k,label,name,len(ix),len(set(g)),np.median(x1),np.median(x2),sum(x1*x2<0),np.median(abs(x1-x2)),np.mean(x1>0),np.mean(x2>0)])
 write('banks',rows,'channels factor k comparison bank windows segments median_days mean_mae local_mae')
 write('periods',bias,'channels factor k comparison channel windows segments first second reversed median_abs_diff first_positive second_positive')
 print('COMPLETE')
if __name__=='__main__':main()

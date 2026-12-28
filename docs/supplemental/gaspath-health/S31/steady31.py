from common31 import *
from recoverfit31 import layout
from fit31 import weight,ci
from scipy.spatial import cKDTree
def maps(x,mode,knots):
 if mode=='linear':return x
 i,j=np.triu_indices(3)
 a=np.concatenate([x,x[...,i]*x[...,j]],-1)
 if mode=='quadratic':return a
 assert mode=='piecewise'
 return np.concatenate([a,np.maximum(x[...,0:1]-knots,0)],-1)
def main():
 h=lock('steady');d=dict(np.load(R/'short.npz'));p=d['period'];g=d['group']
 values=dict(np.load(R/'recfit.npz'))
 c=np.load('runs/sec_v5/base.npz');cuts=np.load('runs/sec_v5/selected.npz')['cuts']
 k=np.flatnonzero(c['last']<cuts[1]);q=c['q'][k];a=c['x'];y=c['y'][:,0];grp=c['s'][k]
 assert np.all(np.diff(q)>=5)
 w=q[:,None]+np.arange(-4,1);z=a[w,1:].mean(1);r=y[w].mean(1)
 stable=np.ptp(a[q[:,None]+np.arange(-29,1),1],1)<50
 raw=d['X']*d['sd']+d['mu'];s=np.load(S/'base.npz');z0=s['Z'][s['period']==0]
 X=raw[:,:,:3];mu=z0.mean(0);sd=z0.std(0)
 f=(X-mu)/sd;Z=(z-mu)/sd
 Y=d['y']+f.mean(1)@s['B'];baselines={'raw':Y,'original':d['y']}
 sample=[];results=[];limits=[];comparison=[];check=[]
 lay=layout(d)
 for pool,take in [('stable',stable),('complete',np.ones_like(stable))]:
  T=Z[take];v=r[take];gg=grp[take]
  counts=np.unique(gg,return_counts=True);use=np.isin(gg,counts[0][counts[1]>=12]);T=T[use];v=v[use];gg=gg[use]
  keys,ids=np.unique(gg,return_inverse=True)
  def center(X):return X-by(X,gg)[ids]
  wt=weight(gg);knots=np.quantile(T[:,0],[.1,.25,.5,.75,.9])
  sample.append([pool,len(v),len(keys),len(q)])
  for mode in ('linear','quadratic','piecewise'):
   A=center(maps(T,mode,knots))
   b=np.linalg.solve((A.T*wt)@A+.001*np.eye(A.shape[1]),(A.T*wt)@center(v))
   out=maps(f,mode,knots).mean(1)@b
   baselines[pool+'_'+mode]=Y-out
  # Proximity to any fitting support, not a guarantee of matching unmeasured state.
  scale=np.array([200.,2.,.5])
  tree=cKDTree((mu+sd*T)/scale)
  i,j=lay['next']
  for phase,k in [('cal',1),('post',2)]:
   for label,idx in [('first',i[p[i]==k]),('second',j[p[i]==k])]:
    vals=X[idx]
    near=tree.query(vals/scale,workers=1)[0]
    outside=(vals[:,:,0]<np.min(T[:,0])*sd[0]+mu[0])|(vals[:,:,0]>np.max(T[:,0])*sd[0]+mu[0])
    limits.append([pool,phase,label,len(idx),np.mean(near<=1),np.sum(np.mean(near<=1,1)>=.9),np.mean(outside),np.sum(np.ptp(vals[:,:,0],1)<50)])
 for code in ('stop','next','late'):
  i,j=lay[code]
  for phase,k in [('fit',0),('cal',1),('post',2)]:
   ok=p[j]==k;I=i[ok];J=j[ok];x1=d['y'][J]-d['y'][I];y1=Y[J]-Y[I]
   check.append([code,phase,len(I),np.mean(y1),np.mean(x1),*np.mean((f[J].mean(1)-f[I].mean(1))*s['B'],axis=0)])
   for name,B in baselines.items():
    r=B[J]-B[I]
    for extra in ['none','paired_plain','paired_tangent']:
     if name=='raw' and extra!='none':continue
     err=r.copy() if extra=='none' else r-(values[extra][J]-values[extra][I])
     results.append([code,phase,name,extra,len(err),err.mean(),abs(err).mean(),np.median(abs(err)),sum(err<0),sum(abs(err)>2)])
     if extra=='none' and k==2:
      ref=abs(x1-(values['paired_tangent'][J]-values['paired_tangent'][I]));diff=ref-abs(r)
      comparison.append([code,name,len(I),sum(diff<0),diff.mean(),*ci(diff)])
 write('steady_sample',sample,'pool endpoints runs possible')
 write('steady_support',limits,'pool phase side runs nearest_coverage near90 outside_load low_movement')
 write('steady',results,'subset phase base extra runs bias mae median_abs negative above2')
 write('steady_effect',comparison,'subset base runs better delta low high')
 write('attribution',check,'subset phase runs raw_delta corrected_delta load inlet pressure')
 print('PASS')
if __name__=='__main__':main()

from data23 import *
def natural():
 guard=lock('safe')
 a=arrays();b=dict(np.load(R/'holds.npz'));fit=(b['f']==0)&b['steady']
 print('fit holds',fit.sum(),sum(fit&b['prior']))
 keep=np.delete(np.arange(b['X'].shape[1]),[3,9,15,21,27,33,39,42])
 X=b['X'][:,keep];Y=b['y'];g=b['g']
 # model of temperature continuation, no upcoming power or other future inputs
 def solve(ix,x):
  _,inv,n=np.unique(g[ix],return_inverse=True,return_counts=True)
  prior=b['prior'][ix]
  w=1/n[inv];w=w/w.sum()
  if prior.any():w=.5*w+.5*w*prior/w[prior].sum()
  z=X[ix];y=Y[ix]
  mu=w@z;sd=np.maximum(np.sqrt(w@((z-mu)**2)),1e-4);m=w@y
  z=(z-mu)/sd
  coef=np.linalg.solve((z.T*w)@z+.03*np.eye(z.shape[1]),(z.T*w)@(y-m))
  return (x-mu)/sd@coef+m
 out=solve(fit,X)
 u=contfeat(a['w'])[:,keep];pred=solve(fit,u)
 for s in np.unique(a['g'][a['f']==0]):
  ii=a['g']==s
  assert (a['f'][ii]==0).all()
  pred[ii]=solve(fit&(g!=s),u[ii])
 # Causal damped slope from the last two 8s means, 32s relaxation
 def decay(x):
  d=-x[:,np.flatnonzero(keep==38)[0]]
  return d[:,None]*4*(1-np.exp(-(4+np.arange(.5,96,1))/32)).reshape(6,16).mean(1)
 for z in [pred,out]:assert np.isfinite(z).all()
 rows=[]
 for period in (1,2):
  for tag,flag in [('all',np.ones(len(g),bool)),('prior',b['prior']),('quiet',~b['prior'])]:
   ix=(b['f']==period)&flag
   for name,q in [('hold',np.zeros_like(Y)),('decay',decay(X)),('ridge',out)]:
    for h in (32,96):
     e=abs(Y[ix,:h//16]-q[ix,:h//16]).mean(1)
     rows.append([period,tag,name,h,ix.sum(),len(set(g[ix])),meanby(e,g[ix]).mean(),e.mean()])
 write('natural_safe',rows,'fold stratum model seconds windows segments mean pooled')
 atomic(R/'safe.npz',t=a['t'],ridge=pred,decay=decay(u),hold_ridge=out,hold_decay=decay(X))
 print('COMPLETE')
if __name__=='__main__':natural()

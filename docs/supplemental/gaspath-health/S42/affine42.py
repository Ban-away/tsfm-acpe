"""Shift response of multivariate linear forecasts. Includes an analytic unit check."""
from base42 import *
def fit_ridge(d,locked):
 x=d['x'];g=d['g'];y=d['y'];tr=d['p']==0;ca=d['p']==1
 s=np.median(x[tr].std(1),0)
 base=x[:,-3:].mean(1)[:,None]
 f=(x-base if locked else x).reshape(len(x),-1)
 mu=f[tr].mean(0);sigma=f[tr].std(0).clip(1.e-8)*np.sqrt(f.shape[1])
 X=np.c_[(f-mu)/sigma,np.ones(len(f))];A=X[tr]
 w=1/np.bincount(g)[g[tr]]/28
 lhs=A.T*w@A;rhs=(A.T*w)@(y-base)[tr].reshape(len(A),9)
 best=np.inf
 for penalty in 10.**np.arange(-7,2):
  coef=np.linalg.solve(lhs+np.diag([penalty]*(len(lhs)-1)+[0]),rhs)
  z=(X[ca]@coef).reshape(-1,3,3)+base[ca]
  cost=mean(abs(z-y[ca])/s,g[ca]).mean()
  if cost<best:best=cost;b=coef;alpha=penalty
 def apply(v):
  u=v[:,-3:].mean(1)[:,None];f=(v-u if locked else v).reshape(len(v),-1)
  return u+(np.c_[(f-mu)/sigma,np.ones(len(f))]@b).reshape(-1,3,3)
 return apply,alpha,best
def main():
 d=data();g=d['g'];x=d['x'];a=np.load(R/'baseline.npz')
 rows=[];assoc=[];result={}
 for lock,name in [(False,'ridge_full'),(True,'ridge_diff')]:
  model,penalty,cost=fit_ridge(d,lock)
  out=model(x);result[name]=out
  if not lock:assert np.max(abs(out-a[name]))<1.e-8
  for k,amp in enumerate([2,20,2]):
   shift=np.eye(3)[k]*amp
   v=model(x[::300]+shift)-out[::300]
   assert np.max(np.ptp(v,0))<1.e-7
   if lock:assert np.max(abs(v-shift))<1.e-7
   for i,h in enumerate([1,3,6]):rows.append([name,penalty,cost,'TNP'[k],h,*v[:,i].mean(0),v[:,i,k].mean()/amp])
 sel=d['p']==0
 for n,u in [('10m',x[:,-1]-x[:,-2]),('30m',x[:,-3:].mean(1)-x[:,-6:-3].mean(1)),('1h',x[:,-6:].mean(1)-x[:,-12:-6].mean(1)),('4h',x[:,-6:].mean(1)-x[:,-30:-24].mean(1)),('future6h',d['y'][:,-1]-x[:,-6:].mean(1))]:
  c=np.stack([np.corrcoef(u[g==h].T)[np.triu_indices(3,1)] for h in np.unique(g[sel])])
  assoc.append([n,len(c),*np.median(c,0),*np.bincount(np.argmax(abs(c),axis=1),minlength=3)])
 save('ridge',**result)
 table('affine',rows,'method penalty calibration offset hour T N P retained')
 table('association',assoc,'span groups TN TP NP strongest_TN strongest_TP strongest_NP')
if __name__=='__main__':main()

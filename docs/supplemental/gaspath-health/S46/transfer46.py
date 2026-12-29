"""Apply saved affine readouts with no calls to an optimizer. Do not recalibrate."""
from fit46 import *
from score46 import labels,scores
def coefficients(card):
 with np.load(R/f'param{card}.npz') as p:return dict(p)
def predict(A,X,q):
 return A@q[:,1:1+A.shape[1]].T +np.einsum('ntk,tk->nt',X,q[:,1+A.shape[1]:])+q[None,:,0]
def models(offset=False):
 d=dict(np.load(R/'offset.npz')) if offset else data()
 a,h,z,v,Y=pieces(d)
 yield 'driver',Y,d
 for card in [2,0,1]:
  net=None if card==2 else np.load(R/(('shift' if offset else 'net')+str(card)+'.npz'))['val']
  coeff=coefficients(card)
  for name in methods(card):
   k='allfit_'+name;pred=np.empty_like(Y)
   for j in range(3):
    A,X=blockcols(a,h,z,v,j,net,name)
    pred[:,:,j]=predict(A,X,coeff[k][j])
   yield name,Y-pred,d
def selected(d):
 e0=np.ptp(d['x'][:,312:416,0].astype(float),1)>d['cut']
 for k in [2,3]:
  a=d['p']==k
  for sub,v in [('all',a),('active',a&d['active']),('first_active',a&e0),('regular',a&~d['active'])]:
   if v.any():yield PH[k],sub,v
def main(second):
 key='other' if second else 'original';guard=lock(key)
 original=pd.read_csv(D/'metrics.csv')
 cut=pd.read_csv(D/'limits.csv',float_precision='round_trip')
 # Read the saved physical bounds with full precision from the original calibration residuals.
 ref=dict(np.load(R/'exact.npz'))
 metrics=[];checks=[];diff=[];Y={};part={}
 for name,r,d in models(second):
  g=d['g']
  if not second:
   target=(d['x'][:,320:,1:].astype(float)-d['driver'][:,320:]).reshape(len(g),30,16,3).mean(2)
   compare=target
   if name!='driver':
    card=next(c for c in [2,0,1] if name in methods(c))
    compare=target-np.load(R/f'read{card}.npz')['allfit_'+name]
   err=abs(compare-r).max()
   assert err<1.e-6,(name,err)
   checks.append([name,len(g),err]);r=compare
  v=abs(r).reshape(len(g),5,6,3).mean(2)
  stat=np.concatenate([v.mean(1,keepdims=True),v],1)
  stat=np.concatenate([(stat/amp).mean(2,keepdims=True),stat],2)
  z=scores(r,'mean');q=ref[name];L,B=q[:3],q[3]
  assert np.allclose(q,cut.query('method==@name and rule=="mean" and regime!="three"').iloc[0][['N','P','T','joint']].to_numpy(dtype=float),atol=1.e-8)
  F=(abs(z)/L>B).any(1)
  hit=[.5*(((z+delta)/L>B).astype(float)+((-z+delta)/L>B).astype(float))*~F[:,None] for delta in (amp,amp*240.5/480)]
  marks=np.column_stack([F,*hit])
  for phase,sub,sel in selected(d):
   e=by(stat[sel],g[sel]);m=by(marks[sel],g[sel])
   u=np.c_[e[:,0],m,e[:,1:].reshape(len(m),-1)]
   Y[name,phase,sub]=u
   if not second and sub!='first_active':
    base=original.query('regime!="three" and phase==@phase and subset==@sub and method==@name and rule=="mean"').iloc[0]
    assert abs(base[labels].to_numpy(float)-u[:,:11].mean(0)).max()<1.e-8
   metrics.append([name,phase,sub,sum(sel),len(m),*u.mean(0)])
 names=labels+[f'{k}{i}' for i in range(1,6) for k in labels[:4]]
 for phase,sub,j in selected(d):
  n=len(set(g[j]))
  if n<=1:continue
  ids=np.random.default_rng(4601).integers(n,size=(5000,n))
  W=np.stack([np.bincount(u,minlength=n)/n for u in ids])
  for lhs in ('joined_pre','parallel_pre'):
   controls=['common','history',lhs.replace('_pre','_rand'),'fine_pre','slow_pre']
   if lhs=='joined_pre':controls+=['parallel_pre']
   for rhs in controls:
    u=Y[lhs,phase,sub]-Y[rhs,phase,sub]
    ci=np.quantile(W@u,[.025,.975],axis=0)
    for i,metric in enumerate(names):
     diff.append([lhs,rhs,phase,sub,metric,n,sum(u[:,i]<0),u[:,i].mean(),*ci[:,i]])
 write(key,metrics,'method phase subset windows groups '+' '.join(names))
 write(key+'_pairs',diff,'method control phase subset metric groups lower delta lo hi')
 if not second:write('readcheck',checks,'method windows max_error')
 print('OK',key,len(metrics),len(diff))
if __name__=='__main__':main(bool(int(sys.argv[1])))

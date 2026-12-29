from common44 import *
from scale44 import smooth
def matrices(P,taus,reset=False):
 # axis 1 receiving block, axis 2 channel, axis 3 driving block
 n=len(P);out=np.zeros((n,6,3,6))
 for j,tau in enumerate(taus):
  r=0. if tau==0 else np.exp(-1/tau)
  hist=smooth(P[:,:320],tau)
  base=hist[:,-8:].mean(1)
  k=r**np.arange(1,17);a=k.mean();u=P[:,320:].reshape(-1,6,16)
  carry=np.zeros((n,6));carry[:,0]=hist[:,-1]
  # Across blocks the exponential transports the end value, not the mean.
  for b in range(6):
   if reset and b:carry[:]=0.
   out[:,b,j]=carry*a
   out[:,b,j,b]+=u[:,b]@((1-k[::-1])/16)
   out[:,b,j,0]-=base
   carry*=r**16
   carry[:,b]+=u[:,b]@((1-r)*r**np.arange(15,-1,-1))
 return out
def explicit(P,taus,gain,reset=False):
 res=[]
 for j,tau in enumerate(taus):
  r=0 if not tau else np.exp(-1/tau)
  z=P[:,0]*gain[:,0,j];y=[]
  for t in range(416):
   b=max(0,(t-320)//16)
   if reset and t>320 and t%16==0:z=np.zeros_like(z)
   z=r*z+(1-r)*P[:,t]*gain[:,b,j]
   if t>=312:y.append(z)
  y=np.array(y).T;res.append(y[:,8:].reshape(-1,6,16).mean(2)-y[:,:8].mean(1,keepdims=True))
 return np.stack(res,2)
def create():
 h=lock('basis');assert not (R/'basis.npz').exists()
 d=data();p=d['p'];tr=p==0;g=d['g'];w=weights(g[tr]);x=d['x'].astype(float);P=x[:,:,0]
 q=pd.read_csv(D/'choice.csv');assert q.pooled.tolist()==[0,0,6] and not q.separate.any() and (q.shared==1).all()
 Y=np.load(R/'bench.npz')['truth'].reshape(len(x),6,16,3).mean(2)
 assert np.allclose(d['y'],Y[:,-1])
 F=np.column_stack([d['c']]+[x[:,320-i:320].mean(1) for i in (16,32,64,128,320)])
 F-=w@F[tr];F/=np.sqrt(w@(F[tr]**2)).clip(1e-5)
 scale=np.median(abs(Y[tr,-1]),0)
 ids=np.random.default_rng(44).choice(len(P),256,replace=False)
 gain=np.random.default_rng(45).normal(size=(len(ids),6,3))
 rows=[];A={}
 for name,taus in [('specific',[0,0,6]),('shared',[1]*3),('instant',[0]*3),('reset',[0,0,6])]:
  m=matrices(P,taus,name=='reset')
  e=np.max(abs(np.einsum('nijk,nkj->nij',m[ids],gain)-explicit(P[ids],taus,gain,name=='reset')))
  assert e<1e-8,e
  # Dimensionless fixed response gains computed on fit data only.
  M=m.sum(-1)/20;A[name]=(m/20).astype('f')
  a=M[tr];b=Y[tr]/scale
  coef=(w@(a*b).mean(1))/(w@(a*a).mean(1))
  A['k_'+name]=coef.astype('f')
  rows.append([name,len(ids),e,*coef])
 save('basis',context=F.astype('f'),scale=scale,Y=Y,**A)
 write('state_check',rows,'method checked max_error speed pressure temperature')
 print('done',scale)
if __name__=='__main__':create()

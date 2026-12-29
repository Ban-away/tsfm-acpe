"""Audit the 61 scalar filter candidates from explicit errors and compressed propagators."""
from common44 import *
def main():
 guard=lock('crosscheck')
 d=data();q=(d['p']==0)&(np.abs(d['dp'])>=60)
 X=d['x'][q,:,0].astype('float64');Y=np.load(R/'bench.npz')['truth'][q]
 assert (np.sum(Y*Y,1)>0).all()
 g=d['g'][q];step=d['dp'][q]
 out=[];coefs=[];tab=pd.read_csv(D/'profile.csv')
 # Unroll power samples by hand and explicitly subtract the fitted trajectory.
 for tau in range(61):
  r=np.exp(-1./tau) if tau else 0.
  state=X[:,0].copy();z=[]
  for j in range(416):
   state=state*r+X[:,j]*(1-r)
   if j>=312:z.append(state)
  s=np.stack(z,axis=1)
  u=s[:,8:]-s[:,:8].mean(1,keepdims=True)
  assert (np.sum(u*u,1)>0).all()
  alpha=(Y*u[...,None]).sum(1).clip(min=0)/(u*u).sum(1)[:,None]
  err=((Y-u[...,None]*alpha[:,None])**2).sum(1)/(Y**2).sum(1)
  for name,i in [('rise',step>0),('fall',step<0),('both',np.ones(len(g),bool))]:
   mean=np.mean([err[i&(g==k)].mean(0) for k in set(g[i])],0)
   for code,val in zip(['speed','pressure','temperature'],mean):
    old=tab.loc[(tab.tau==tau)&(tab.direction==name)&(tab.channel==code),'loss'].item()
    out.append([name,code,tau,val,abs(old-val)])
  w=r**np.arange(1,17)
  coefs.append([tau,w.mean(),w[-1],(1-w[-1])/16,(1-r)/16])
 assert len(out)==len(tab) and max(t[-1] for t in out)<1e-9
 write('shape_audit',out,'direction channel tau explicit_loss disagreement')
 write('transport',coefs,'tau inherited_mean inherited_end first_input last_input')
 print('confirmed',len(out),'mean squared shape losses')
if __name__=='__main__':main()

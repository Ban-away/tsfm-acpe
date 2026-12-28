"""A causal differential feature is exactly zero for any constant boundary history."""
from base30 import *
def thermal(a):
 out=[]
 for tau in [2.,8.,24.]:
  r=a.copy();f=np.exp(-1/tau)
  for k in range(1,64):r[:,k]=r[:,k-1]+(1-f)*(a[:,k]-r[:,k-1])
  v=a-r
  out.extend([v[:,-30:].mean(1),v[:,-1,:1]])
 return np.column_stack(out)
def fieldv(d):
 x=thermal(d['h']);tr=d['period']==0
 assert abs(thermal(np.repeat(d['h'][::123,-1:],64,1))).max()==0.
 sd=np.sqrt(np.mean(x[tr]**2,axis=0)).clip(1.e-6)
 return np.arcsinh(x/sd).clip(-4,4)
def simple(d):
 j=targets(d);idx=np.flatnonzero((d['period']==0)&(d['step']>0))
 g=d['grp'][idx];_,a,n=np.unique(g,return_inverse=True,return_counts=True)
 wt=1/n[a]/len(n);v=fieldv(d);x=v[idx]-v[idx-1];y=d['err'][idx]-d['err'][idx-1]
 b=np.linalg.solve((x.T*wt)@x+.02*np.eye(12),(x.T*wt)@y)
 return v@b
def slope(d):
 x=fieldv(d);j=targets(d)
 # Four excitations. A zero current excitation gives exactly zero adaptive response.
 x=np.tanh(.5*x[:,[0,4,8,9]])
 t=np.arange(48)-23.5;t=t/np.linalg.norm(t);r=[]
 for lo in range(0,len(j),512):
  a=j[lo:lo+512];K=x[a[:,None]+np.arange(-48,0)]
  P=K-K.mean(1,keepdims=True)-t[None,:,None]*(K*t[None,:,None]).sum(1,keepdims=True)
  M=P.transpose(0,2,1)@P/48+.1*np.eye(4)
  v=np.linalg.solve(M,x[a,:,None])
  w=.5*(P@v)[:,:,0]/48
  u=np.c_[w[:,::-1].cumsum(1),np.zeros(len(w))]
  r.append(w*(.2/np.ptp(u,axis=1).clip(.2))[:,None])
 return np.vstack(r)
def extension(d,j):
 out=slope(d);_,_,ref,gid=index(d)
 for name in ('dridge','odd','oneway','positive','smallnet','oddrandom'):
  if name=='dridge':v=simple(d)
  else:
   v=np.mean([np.load(R/f'{name}_{s}.npz')['b'].astype(float) for s in seeds],axis=0)
  b=v[j]-v[ref].mean(1)[gid[j]]
  yield name,b,out
  if name in ('dridge','odd'):yield name+'_only',b,out*0

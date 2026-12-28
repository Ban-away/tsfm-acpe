"""Aligned episode input. Match earlier timestamps, ignore current temperature in all features."""
from base30 import *
A=Path('runs/s26_codex')
def build():
 a=dict(np.load(A/'aligned.npz'));s=dict(np.load(A/'short.npz'));d=data()
 assert np.array_equal(a['i'],s['i']) and np.array_equal(a['g'],d['grp'][a['i']])
 assert np.array_equal(a['f'],d['period'][a['i']]) and abs(d['Y']-d['temp'].mean(1)).max()<1.e-7
 w=a['w'];z=w[:,:,-8:].mean(2);Y=z[:,-16:].mean(1)-z[:,56:64].mean(1)
 assert abs(z-w[:,:,9]).max()<1.e-7
 n=len(Y);h=np.empty((n,2,768),'f');pred=np.empty((n,2))
 for k in (0,1):
  with np.load(R/f'second{k}.npz') as u:
   assert np.array_equal(a['t'][k::2],u['t'])
   h[k::2]=u['H'];pred[k::2]=u['p']
 assert np.isfinite(h).all() and np.isfinite(pred).all()
 base=Y-s['linear'][:,1,2]
 return a,s,Y,base,h,pred
def drivers(w):
 p=w[:,:,1]
 raw=p[:,64:]-p[:,56:64].mean(1,keepdims=True)
 u=np.column_stack([np.zeros(len(p)),raw]);blocks=np.concatenate([raw.reshape(len(u),12,8).mean(2),np.diff(raw.reshape(len(u),12,8).mean(2),axis=1)],1)
 obs=[]
 for tau in (4.,16.,48.):
  r=u.copy();alpha=np.exp(-1/tau)
  for j in range(1,len(u[0])):r[:,j]=r[:,j-1]+(1-alpha)*(u[:,j]-r[:,j-1])
  obs.append(r[:,-16:].mean(1))
 dyn=np.column_stack([blocks,*obs,raw[:,-16:].mean(1),np.abs(raw).mean(1)])
 assert dyn.shape[1]==28
 f=w[:,:64];x=f[:,:,1];N=f[:,:,4]/np.sqrt((f[:,:,6]+273.15)/288.15)
 T=f[:,:,-8:].mean(2);pr=f[:,:,5]*1000
 z=np.stack([x,N,T,pr],2);past=(z-z[:,56:64].mean(1,keepdims=True)).reshape(len(w),4,16,4).mean(2)
 env=np.column_stack([x[:,-8:].mean(1),f[:,56:64,6:8].mean(1),past.reshape(len(w),-1)])
 return dyn,env
def normalized(a):
 x,c=drivers(a['w']);tr=a['f']==0
 x=np.arcsinh(x/np.sqrt((x[tr]**2).mean(0)).clip(1.e-4)).clip(-4,4)
 c=np.arcsinh((c-c[tr].mean(0))/c[tr].std(0).clip(1.e-4)).clip(-4,4)
 return x,c
def regression(x,y,g,f,reg=.01):
 ix=f==0;_,b,n=np.unique(g[ix],return_inverse=True,return_counts=True)
 wt=1/n[b]/len(n);sd=np.sqrt(wt@(x[ix]**2)).clip(1.e-6);u=x/sd
 m=u[ix].T*wt
 return u@np.linalg.solve(m@u[ix]+reg*np.eye(u.shape[1]),m@y[ix])

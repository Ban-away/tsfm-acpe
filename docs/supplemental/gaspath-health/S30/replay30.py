from base30 import *
from scipy.signal import lfilter
def consecutive(x,last=None):
 if last is None:t=np.zeros_like(x[...,:1])
 else:t=last[...,None]
 prev=np.concatenate([t,x[...,:-1]],-1)
 return np.where(x*prev>0,np.sign(x)*np.minimum(abs(x),abs(prev)),0)
def innovation(z,beta=.25):
 # Every row is a segment (or a change from the original history in one trial).
 return z-lfilter([0,beta],[1,beta-1.],z,axis=-1)
def track(z,g):
 v=np.empty_like(z)
 for j in np.unique(g):
  q=g==j;v[q]=innovation(z[q])
 return v
def ridge(d,j):
 x,dx=field(d);g=d['grp'];tr=(d['period']==0)&(d['step']>=48)
 _,a,n=np.unique(g[tr],return_inverse=True,return_counts=True)
 wt=1/n[a]/len(n);X=dx[tr];m=X.T*wt
 b=np.linalg.solve(m@X+.03*np.eye(X.shape[1]),m@d['err'][tr])
 pred=dx[j]@b
 # Mechanical response excluded. Three boundary variables plus thermal lag.
 X=x[:,[0,1,2,18]];X=np.tanh(.5*X)
 _,prev,ref,gid=index(d);q=X[j]-X[ref].mean(1)[gid[j]]
 t=np.arange(48)-23.5;t=t/np.linalg.norm(t);r=[]
 for lo in range(0,len(j),512):
  jj=j[lo:lo+512];K=X[jj[:,None]+np.arange(-48,0)]
  P=K-K.mean(1,keepdims=True)-t[None,:,None]*(K*t[None,:,None]).sum(1,keepdims=True)
  M=P.transpose(0,2,1)@P/48+.1*np.eye(4)
  v=np.linalg.solve(M,q[lo:lo+len(jj),:,None])
  w=.5*(P@v)[:,:,0]/48
  a=np.c_[w[:,::-1].cumsum(1),np.zeros(len(w))]
  r.append(w*(.2/np.ptp(a,axis=1).clip(.2))[:,None])
 return pred,np.vstack(r)
def group_files(mode,sd):
 return R/f'{mode}_{sd}.npz'
def nets(j,mode,style='main',folder=None):
 out=[]
 for sd in seeds:
  fn=group_files(mode,sd)
  with np.load(fn) as v:
   assert np.array_equal(v['j'],j) and fn.with_suffix('.pt').exists()
   out.append([v[style+'_'+key].astype(float) for key in ('b','w','e','v')])
 return [np.mean(vals,axis=0) for vals in zip(*out)]
def methods(d,j):
 b=np.zeros(len(j));w=np.zeros((len(j),48))
 yield 'fixed',b,w
 yield 'rolling',b,w+1./48
 v=np.load(S/'Bweights.npz')
 assert np.array_equal(np.load(S/'simple.npz')['ix'],j)
 for m in ['bounded','strict','kernel20','zeroKernel','signedKernel']:yield 'old_'+m,b,v[m]
 m,u=ridge(d,j);yield 'ridge',m,w;yield 'slope',m,u
 for mode in ('split','external','tiny','static','noheat','free','random'):
  for style in (['main','nobridge','noadapt','oldbound'] if mode=='split' else ['main']):
   m,u,e,t=nets(j,mode,style)
   rec=d['err'][j]-m-np.sum(u*d['err'][j[:,None]+np.arange(-48,0)],1)
   assert abs(e-rec).max()<2.e-5 and abs(t-track(rec,d['grp'][j])).max()<2.e-5
   yield (mode if style=='main' else style),m,u
 for s in seeds:
  v=np.load(group_files('split',s));yield 'split'+str(s),v['main_b'].astype(float),v['main_w'].astype(float)
class Design:
 def __init__(self,d):
  self.d=d;self.j=j=targets(d);g=d['grp'];self.grp=g[j];f=d['period'][j]
  a=d['step'][j];self.prev=j[:,None]+np.arange(-48,0)
  assert (g[self.prev]==g[j,None]).all() and (a>=48).all()
  self.c=(a>48)&(f==1);self.l=(a>48)&(f==2)
  self.valid=a>48
  self.phase=d['move'][j]
  self.event=d['case'][j]
  self.cohorts={'late':self.l,'excluding':self.l&~self.event,'moving':self.l&self.phase,'small':self.l&~self.phase}
  self.rows={}
  v=dict(np.load(S/'trials.npz'))
  for h in (0,24,72,168):
   take=np.where(v['a'][:,2]==h)[0]
   info=v['a'][take];pos=info[:,0,None]+np.arange(2*h+192);gg=info[:,3]
   assert (g[pos]==gg[:,None]).all() and (d['period'][pos]==2).all() and (d['step'][pos]>=96).all()
   ii=np.searchsorted(j,pos)
   assert (j[ii]==pos).all() and (j[ii-1]==pos-1).all()
   t=np.arange(pos.shape[1]);s=np.minimum(1.,(t+.5)/max(1,h*2)) if h else np.ones(len(t))
   s[-48:]=0
   prev=np.lib.stride_tricks.sliding_window_view(np.r_[np.zeros(48),s],49)
   check=np.stack([v['p'][v['k']==k] for k in take])
   assert np.allclose(check,prev[None])
   self.rows[h]=(ii,gg,s,prev[:,:48])
 def raw(self,b,w):
  return self.d['err'][self.j]-b-(w*self.d['err'][self.prev]).sum(1)
 def score(self,y):
  z=consecutive(y);z[~self.valid]=0;return z
 def cutoff(self,z):return np.quantile(abs(z[self.c]),.99,method='higher')
 def experiment(self,z,y,w,h,amp,cut,fast=False):
  i,g,p,history=self.rows[h];r=2*h;end=r+144;orig=z[i]
  sig=p[None]-(w[i]*history[None]).sum(2)
  if fast:sig=innovation(sig)
  # At the first injected point the preceding observation is the true unmodified sample.
  sign=np.array([-1.,1.])[:,None,None]
  score=consecutive(y[i][None]+amp*sign*sig[None],np.broadcast_to(y[i[:,0]-1],(2,len(i))))
  good=(sign*score>cut)&(abs(orig)[None]<=cut)
  rev=(-sign*score>cut)&(abs(orig)[None]<=cut)
  plateau=good[:,:,r:end];reverse=rev[:,:,end:]
  val=np.stack([sig[:,r],sig[:,r+47],sig[:,end-1],plateau.mean((0,2)),plateau.all(0).mean(1),
   plateau.any(2).mean(0),plateau.any(2).all(0),reverse.any(2).mean(0),reverse.mean((0,2)),
   abs(sig[:,end:]).max(1),good[:,:,:max(1,r)].any(2).mean(0),plateau[:,:,0:12].mean((0,2)),
   (abs(orig[:,r:end])>cut).mean(1)],1)
  return by(val,g),sig
def bgevents(z,cut,mask,g):
 hit=(abs(z)>cut)&mask
 sign=np.sign(z)*hit;prior=np.r_[0,sign[:-1]]
 earlier=np.r_[0,0,sign[:-2]]
 new=hit&~(((sign==prior)&(np.roll(g,1)==g))|((sign==earlier)&(np.roll(g,2)==g)))
 return int(sum(new)),sum(new)*200/sum(mask)

from pathlib import Path
import numpy as np,pandas as pd,os,sys,hashlib,fcntl
D=Path('reports/s33_codex'); R=Path('runs/s33_codex'); A=Path('runs/s26_codex')
def lock(label):
 f=(R/(label+'.lock')).open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return f
def save(key,**kw):
 tmp=R/(key+'.tmp.npz');np.savez(tmp,**kw);tmp.replace(R/(key+'.npz'))
def write(key,rows,keys):
 df=pd.DataFrame(rows,columns=keys.split())
 assert len(df) and df.notna().all().all() and np.isfinite(df.select_dtypes('number')).all().all(),key
 tmp=D/(key+'.tmp');df.to_csv(tmp,index=False,float_format='%.10f');tmp.replace(D/(key+'.csv'))
def by(x,g):return np.stack([x[g==k].mean(0) for k in np.unique(g)])
def ci(x):
 j=np.random.default_rng(202632).integers(len(x),size=(5000,len(x)))
 return np.quantile(x[j].mean(1),[.025,.975])

S=Path('runs/s32_codex')
def sig(*paths):
 h=hashlib.sha256()
 for p in paths:
  with open(p,'rb') as f:
   for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
 return h.hexdigest()
def get():
 d=dict(np.load(S/'input.npz'));b=np.load(S/'secondary.npz')
 d['part']=np.r_[np.zeros(len(d['y']),int),np.ones(len(b['y']),int)]
 d['p']=np.r_[d['p'],np.full(len(b['y']),3)]
 for k in ['x','g','dp','y']:d[k]=np.concatenate([d[k],b[k]])
 assert len(d['y'])==53752 and [len(set(d['g'][d['p']==i])) for i in range(4)]==[28,17,30,30]
 return d
def coords(x):
 v=[np.zeros_like(x[:,:,0])]
 for t in (4,8,16,32):
  a=x[:,:,0].copy();q=np.exp(-1/t)
  for j in range(1,160):a[:,j]=q*a[:,j-1]+(1-q)*x[:,j,0]
  a-=a[:,56:64].mean(1,keepdims=True)
  v.append(.016*a)
 u=np.stack(v,1)
 return x[:,None,:64,3]-u[:,:,:64],u[:,1:,-16:].mean(2)

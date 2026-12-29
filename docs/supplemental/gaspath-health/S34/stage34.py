from pathlib import Path
import numpy as np,pandas as pd,os,sys,hashlib,fcntl
D=Path('reports/s34_codex'); R=Path('runs/s34_codex')
def lock(label):
 f=(R/(label+'.lock')).open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return f
def save(key,**kw):
 tmp=R/(key+'.tmp.npz');np.savez(tmp,**kw);tmp.replace(R/(key+'.npz'))
def write(key,rows,keys):
 df=pd.DataFrame(rows,columns=keys.split())
 assert len(df) and df.notna().all().all() and np.isfinite(df.select_dtypes('number')).all().all(),key
 tmp=D/(key+'.tmp');df.to_csv(tmp,index=False,float_format='%.10f');tmp.replace(D/(key+'.csv'))
def by(x,g):return np.stack([x[g==k].mean(0) for k in np.unique(g)])
def sig(*paths):
 h=hashlib.sha256()
 for p in paths:
  with open(p,'rb') as f:
   for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
 return h.hexdigest()
def history(w):
 P=w[:,:,0].astype(float);T=w[:,:320,1].astype(float)
 P-=P[:,312:320].mean(1,keepdims=True)
 T-=T[:,312:320].mean(1,keepdims=True)
 out=[T];F=[]
 for t in (8,32):
  a=P[:,:320].copy();q=np.exp(-1/t)
  for j in range(1,320):a[:,j]=q*a[:,j-1]+(1-q)*P[:,j]
  a-=a[:,312:320].mean(1,keepdims=True)
  out.append(T-.016*a)
 return np.stack(out,1)

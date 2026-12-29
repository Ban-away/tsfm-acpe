from pathlib import Path
import numpy as np,pandas as pd,os,sys,hashlib,fcntl
D=Path('reports/s46_codex'); R=Path('runs/s46_codex')
def lock(label):
 f=(R/(label+'.lock')).open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return f
def save(name,**kw):
 key=name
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

def data():return dict(np.load(R/'episodes.npz'))
PH=['fit','cal','late','short']
amp=np.array([20.,5.,1.])
def effect(mat,g):
 # Each column represents one time interval. Give each segment equal total weight.
 w=weights(g);v=mat-w@mat
 a=v.T@(v*w[:,None])
 sd=np.sqrt(np.diag(a));rho=a/np.outer(sd,sd)
 return [np.diag(rho,1).mean(),rho[0,-1],np.diag(a).mean()/a.mean(),np.sqrt(a.mean()),sd.mean()]

def weights(g):
 _,i,n=np.unique(g,return_inverse=True,return_counts=True)
 return 1/n[i]/len(n)

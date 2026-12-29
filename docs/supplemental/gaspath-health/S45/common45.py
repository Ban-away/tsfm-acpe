from pathlib import Path
import numpy as np,pandas as pd,os,sys,hashlib,fcntl
D=Path('reports/s45_codex'); R=Path('runs/s45_codex')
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
A=Path('runs/s35_codex')
def data():
 return dict(np.load('runs/s36_codex/bench.npz'))
def weights(g):
 _,i,n=np.unique(g,return_inverse=True,return_counts=True)
 return 1/n[i]/len(n)

O=Path('runs/s44_codex')
def masks(d):
 h=d['hi'];p=d['p']
 return dict(fit=p==0,cal=p==1,late=p==2,disjoint=(p==4)&~d['overlap'],short=p==3)
def rate(r,g):
 z=np.maximum(r.min(1),-r.max(1)).clip(0)
 w=weights(g)
 def q(x):return np.quantile(x,.99,method='inverted_cdf',weights=w)
 a=np.array([q(u) for u in z.T])
 b=q((z/a).max(1))
 return a,b
def flags(r,L):
 a,b=L
 return ((r/a>b).all(1)|(-r/a>b).all(1))
def residual(model='internal',two=2):
 Y=np.load(O/'basis.npz')['Y'][:,-two:]
 return np.stack([Y-np.load(O/f'{model}_{s}.npz')['pred'][:,-two:] for s in range(440,445)])
def marks(d,r):
 c=d['p']==1
 return np.stack([flags(u,rate(u[c],d['g'][c])) for u in r])

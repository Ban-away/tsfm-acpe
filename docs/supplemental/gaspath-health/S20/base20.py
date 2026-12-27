from pathlib import Path
import numpy as np,pandas as pd,os,fcntl,sys
D=Path('reports/s20_codex');R=Path('runs/s20_codex')
names=np.array([220,221,222,223,224,227,228,229])
def guard(name):
 f=(R/f'{name}.lock').open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return f
def write(name,rows,cols):
 df=pd.DataFrame(rows,columns=cols.split());assert len(df)>0
 tmp=D/(name+'.tmp');df.to_csv(tmp,index=False,float_format='%.8f');tmp.replace(D/(name+'.csv'))
def cache(name,**kw):
 tmp=R/(name+'.tmp.npz');np.savez(tmp,**kw);tmp.replace(R/(name+'.npz'))
def load():
 with np.load(R/'stable.npz') as f:return tuple(f[k] for k in ['a','hist','T'])
def by(v,g):return np.stack([v[g==k].mean(0) for k in np.unique(g)])
def loc(T):
 return np.stack([T[...,c]-np.median(T[...,names!=k],-1) for c,k in enumerate(names)],-1)
def shape(T,c):
 u=np.delete(T,c,axis=-1);return u-u.mean(-1,keepdims=True)
limits=np.array([200,2,.5,40,15])
def refs(a,j,policy):
 b=(a[:,2]<a[j,1])&(a[:,0]!=a[j,0])
 if policy=='fit':b&=a[:,3]==0
 if policy=='cal':b&=a[:,3]==1
 if policy=='static':
  b&=(a[:,3]<2)
 return np.flatnonzero(b)
def distance(z,ix,j):
 return abs(z[ix]-z[j])/limits

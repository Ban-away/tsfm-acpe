from pathlib import Path
import numpy as np,pandas as pd,os,fcntl,sys,hashlib
R=Path('runs/s21_codex');D=Path('reports/s21_codex')
seeds=[42,123,789]
def guard(name):
 f=(R/f'{name}.lock').open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return f
def write(name,rows,cols):
 df=pd.DataFrame(rows,columns=cols.split());assert len(df)>0
 tmp=D/(name+'.tmp');df.to_csv(tmp,index=False,float_format='%.9f');tmp.replace(D/(name+'.csv'))
def cache(name,**kw):
 tmp=R/(name+'.tmp.npz');np.savez(tmp,**kw);tmp.replace(R/(name+'.npz'))
def load():
 with np.load(R/'base.npz') as f:return {k:f[k] for k in f.files}
def by(v,g):return np.stack([v[g==k].mean(0) for k in np.unique(g)])
def center(v,age):
 return v-v[np.arange(len(v))[:,None]-age[:,None]+np.arange(48)].mean(1)
def transform(v):
 t=np.arange(48)-23.5
 return v-v.mean(-1,keepdims=True)-((v@t)/(t@t))[...,None]*t

"""Aligned daily windows, negative controls and stage-only outputs."""
from pathlib import Path
import numpy as np,pandas as pd,os,fcntl,sys,hashlib
D=Path('reports/s31_codex');R=Path('runs/s31_codex');S=Path('runs/s21_codex')
def lock(name):
 z=(R/(name+'.lock')).open('a');fcntl.flock(z,fcntl.LOCK_EX|fcntl.LOCK_NB);return z
def sig(*paths):
 h=hashlib.sha256()
 for p in paths:
  with open(p,'rb') as f:
   for raw in iter(lambda:f.read(1<<20),b''):h.update(raw)
 return h.hexdigest()
def save(name,**kw):
 tmp=R/(name+'.tmp.npz');np.savez(tmp,**kw);tmp.replace(R/(name+'.npz'))
def write(name,rows,keys):
 a=pd.DataFrame(rows,columns=keys.split());assert len(a)>0 and a.notna().all().all() and np.isfinite(a.select_dtypes('number')).all().all(),name
 p=D/(name+'.tmp');a.to_csv(p,index=False,float_format='%.10f');p.replace(D/(name+'.csv'))
def load():return dict(np.load(R/'daily.npz'))
def by(x,g):return np.stack([x[g==p].mean(0) for p in np.unique(g)])
def shape_dist(v,a,b):return np.sqrt(np.mean((v[b]-v[a])**2,axis=-1))
def pairs(d):
 start,end=d['start'],d['end']
 i=[];j=[];a=[];b=[];c=[];z=[]
 for r,(u,v) in enumerate(zip(start,end)):
  days=np.arange(u,v+1,4);days=days[(d['age'][days]%48)==0]
  a.extend(days[:-1]);b.extend(days[1:])
  rng=np.arange(u,v+1)
  for n in (4,8,12):
   back=rng[:-n];later=rng[n:]
   q=(d['age'][later]-d['age'][back])==n*12
   i.extend(back[q]);j.extend(later[q])
 return tuple(map(lambda x:np.asarray(x,int),(i,j,a,b)))
def prep():
 hold=lock('prep')
 d=dict(np.load(S/'base.npz'));f=d['period'];g=d['grp'];step=d['step']
 raw=np.load('runs/s26_codex/aligned.npz')['end']
 cuts=np.flatnonzero(step==0);ends=np.r_[cuts[1:],len(g)]
 assert np.array_equal(np.bincount(f[cuts]),[28,17,30])
 assert (np.diff(raw)>0).all() and np.all(np.diff(raw)[step[1:]>0]==1800)
 ii=np.unique(np.r_[np.flatnonzero((step>=47)&((step-47)%12==0)),ends-1])
 ix=ii[:,None]+np.arange(-47,1);assert (g[ix]==g[ii,None]).all() and np.all(np.diff(raw[ix])==1800)
 start=np.searchsorted(ii,cuts+47);end=np.searchsorted(ii,ends-1)
 assert np.array_equal(ii[start],cuts+47) and np.array_equal(ii[end],ends-1)
 age=step[ii]-47;X=d['z'][ix];Y=d['r'][ix].mean(1);T=d['temp'][ix].mean(1)
 V=T-T.mean(1,keepdims=True)
 assert abs((T.mean(1)-X.mean(1)@d['B'])-Y).max()<1.e-7
 assert abs(V.sum(1)).max()<1.e-7
 day=dict(i=ii,X=X,y=Y,v=V,aux=d['aux'][ix].mean(1),Z=d['Z'][ix].mean(1),dist=d['dist'][ix].mean(1),period=f[ii],age=age,start=start,end=end,group=np.searchsorted(cuts,ii,side='right')-1,case=d['case'][ii],gap=(raw[cuts[1:]]-raw[ends[:-1]-1]-1800)/3600)
 i,j,a,b=pairs(day)
 assert np.all(day['group'][i]==day['group'][j]) and np.all(ii[j]-ii[i]>=48)
 assert np.all(ii[b]-ii[a]==48)
 p=f[ii];rows=[]
 for k in range(3):
  u=start[1:][p[start[1:]]==k];t=end[:-1][p[start[1:]]==k]
  H=abs(Y[u]-Y[t]);W=shape_dist(V,t,u)
  if k==2:assert abs(H.mean()-2.447)<.001 and (H>2).sum()==13
  rows.append([k,sum(f==k),sum(p==k),len(u),sum(p[j]==k),sum(p[b]==k),H.mean(),np.median(H),sum(H>2),np.corrcoef(H,W)[0,1]])
 write('daily',rows,'fold endpoints windows boundaries internal_pairs adjacent_days previous_mae previous_median above_two spatial_corr')
 save('daily',**day)
 print('PASS',rows)
if __name__=='__main__':prep()

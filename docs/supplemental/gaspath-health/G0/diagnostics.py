"""G0b diagnostic only. Reads the existing protected S20 cache, never a database."""
from pathlib import Path
import numpy as np
import csv,os,sys
names=['Speed (rpm)','Discharge pressure (kPa)','Mean exhaust (C)','Spread (C)']+[f'Probe {j} minus mean (C)' for j in range(1,9)]
def mad(x):
 return 1.4826*np.median(abs(x-np.median(x,axis=0)),axis=0)
def model(x,y,ref,group):
 g,j,n=np.unique(group[ref],return_inverse=True,return_counts=True)
 w=1/n[j]/len(g)
 k=np.quantile(x[ref,0],[.2,.4,.6,.8])
 u=np.column_stack([x,np.maximum(0,x[:,0,None]-k),x[:,0,None]*x[:,1:]])
 mu=w@u[ref];sd=np.sqrt(w@((u[ref]-mu)**2)).clip(1e-8)
 a=np.column_stack([np.ones(len(u)),(u-mu)/sd])
 H=a[ref].T*w
 b=np.linalg.solve(H@a[ref]+np.diag([0]+[.0053]*(a.shape[1]-1)),H@y[ref])
 return a@b
def support(x,g,ref):
 from scipy.spatial import cKDTree
 z=x/[200,2,.5];sets=[]
 for i in np.unique(g[ref]):
  tree=cKDTree(z[ref&(g==i)])
  ids=tree.query_ball_point(z,1+1e-10,p=np.inf)
  base=x[ref&(g==i)]
  sets.append(np.array([bool(t) and ((abs(base[t]-p)<=[200,2,.5]).all(1)).any() for p,t in zip(x,ids)]))
 return np.sum(sets,axis=0)
def summarize(g,ph,tm,r,count,out):
 months=tm.astype('datetime64[m]').astype('datetime64[M]').astype(int)
 mm=np.arange(months.min(),months.max()+1)
 rows=[];stats=[];plot=[]
 for p in (1,2):
  ok=(ph==p)&(count>=3)
  keep=[i for i in np.unique(g[ok]) if (ok&(g==i)).sum()>=5]
  good=ok&np.isin(g,keep)
  if keep:
   values=[r[good&(g==i)] for i in keep]
   inside=np.median([mad(a) for a in values],axis=0)
   between=mad(np.array([np.median(a,axis=0) for a in values]))
   for j,key in enumerate(names):stats.append([p,key,len(keep),inside[j],between[j] if len(keep)>1 else ''])
  for m in mm:
   allm=(months==m)&(ph==p)
   eligible=[r[allm&good&(g==i)] for i in keep if (allm&good&(g==i)).sum()>=3]
   val=np.median([np.median(v,axis=0) for v in eligible],axis=0) if len(eligible)>=2 else None
   date=str(np.datetime64(int(m),'M'))
   rows.append([p,date,int(allm.sum()),int((ok&allm).sum()),len(eligible),*(val if val is not None else ['']*12)])
   plot.append((p,m,allm.sum(),(ok&allm).sum(),val))
 def save(n,header,rows):
  with (out/(n+'.csv')).open('x',newline='') as f:
   w=csv.writer(f);w.writerow(header);w.writerows(rows)
 save('months',['phase','month','stable','supported','eligible_groups',*names],rows)
 save('noise',['phase','target','groups','within_mad','between_mad'],stats)
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(7,2,figsize=(15,17),sharex=True,layout='constrained')
 for col,p in enumerate([1,2]):
  ax=axes[0,col];l=[v for v in plot if v[0]==p]
  ax.bar(mm,[v[2] for v in l],color='#c1cbd2',label='Stable')
  ax.bar(mm,[v[3] for v in l],color='#236d79',label='In support')
  ax.set_title(['Check period','Evaluation period'][col]);ax.legend()
 for i,ax in enumerate(axes[1:].flat):
  for p,color in [(1,'#236d79'),(2,'#ac5934')]:
   v=[x for x in plot if x[0]==p]
   ax.plot(mm,[x[4][i] if x[4] is not None else np.nan for x in v],'.-',color=color)
   for _,m,total,sup,z in v:
    if total and z is None:ax.axvspan(m-.5,m+.5,color='#eed9c1',alpha=.6,lw=0)
  ax.axhline(0,color='#687982',lw=.6);ax.set_title(names[i],fontsize=10)
 for ax in axes[-1]:
  ax.set_xticks(mm[::6],[str(np.datetime64(int(m),'M')) for m in mm[::6]],rotation=45)
 fig.suptitle('Fixed reference diagnostics only. Blank: no eligible period data. Shaded: stable but insufficient support.')
 fig.savefig(out/'residuals.pdf');plt.close(fig)
def main():
 assert __debug__
 root=Path('/home/qy/weixw')
 assert Path.cwd().resolve()==root
 out=root/'runs/g0_codex'
 assert out.resolve()==out
 os.umask(0o077);out.mkdir(exist_ok=False)
 os.environ.update(HOME=str(root),MPLCONFIGDIR=str(out/'mpl'),TMPDIR=str(out))
 with np.load('runs/s20_codex/stable.npz') as z:
  a=z['a'];h=z['hist'];T=z['T']
 g,first,last,phase,tm=a.T
 assert np.array_equal(np.bincount(phase),[1306,3109,6290])
 assert np.min(np.diff(tm))>=65 and np.all(first<=tm-63) and np.all(last>=tm)
 for p in [0,1]:
  assert max(last[phase==p])<min(first[phase==p+1])
  assert not set(g[phase==p])&set(g[phase>p])
 z=h[:,-30:].mean(1);x=z[:,:3]
 mean=T.mean(1)
 y=np.column_stack([z[:,3:5],mean,np.ptp(T,axis=1),T-mean[:,None]])
 assert y.shape==(10705,12) and np.isfinite(np.c_[x,y]).all()
 ref=phase==0;count=support(x,g,ref)
 for p,n,m in [(1,259,15),(2,51,8)]:
  ok=(phase==p)&(count>=3)
  assert ok.sum()==n and len(set(g[ok]))==m
 pred=model(x,y,ref,g)
 fake=y.copy();fake[~ref]=1e5
 assert np.array_equal(pred,model(x,fake,ref,g))
 summarize(g,phase,tm,y-pred,count,out)
 print('Diagnostics only. Locked support gate failed. G1 disabled.')
if __name__=='__main__':main()

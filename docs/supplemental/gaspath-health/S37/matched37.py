"""Descriptive matched comparisons. No health labels, no refit of the monitor."""
from pathlib import Path
import numpy as np,pandas as pd,json
from scipy.spatial import cKDTree
D=Path('reports/s37_codex')
def minute():
 root=Path('runs/minute_v1')
 fields=json.loads((root/'fields.json').read_text())
 raw=np.memmap(root/'minute.dat',dtype='<f8',mode='r').reshape(-1,len(fields))
 M=pd.read_pickle('runs/sec_v4/minmask.pkl')
 ix=np.argsort(raw[:,0])
 assert np.array_equal(raw[ix,0]+28800,M.index.values.astype('datetime64[s]').astype(int))
 def x(j):return np.asarray(raw[ix,fields.index('P%d_mean'%j)])
 return M,x
def blocks():
 M,x=minute()
 pieces=[]
 for g,frame in M[M.usable].groupby('segment'):
  start=M.index.get_loc(frame.index[0])
  assert np.all(np.diff(frame.index.values.astype('datetime64[m]').astype(int))==1)
  pieces.extend(range(start+120,start+len(frame)-29,30))
 a=np.asarray(pieces)[:,None]+np.arange(30)
 assert M.usable.values[a].all() and (M.segment.values[a]==M.segment.values[a[:,:1]]).all()
 assert np.all(np.diff(a.ravel())>0)
 t=(x(90)+x(94))/2
 P=x(155);T=np.mean([x(j) for j in [220,221,222,223,224,227,228,229]],axis=0)
 def f(v):return v[a].mean(1)
 z=pd.DataFrame({'g':M.segment.values[a[:,0]],'day':M.index.values[a[:,0]].astype('datetime64[m]').astype(int)/1440,'power':f(P),'span':np.ptp(P[a],axis=1),'inlet':f(t),'TinRange':np.ptp(t[a],axis=1),'bar':f(x(66)),'N':f(x(262)/np.sqrt((t+273.15)/288.15)),'CP':f(x(60))*1000,'T':f(T),'F':f(x(86)),'D':f(x(77))})
 for k in [220,221,222,223,224,227,228,229]:z['probe'+str(k)]=f(x(k))
 assert np.allclose(z['T'],z.filter(regex='^probe').mean(axis=1),equal_nan=True)
 keep=(z.span<=60)&(z.TinRange<=1)&(z.power>=3000)
 print('selected',len(z),sum(keep))
 assert np.isfinite(z[keep]).all().all()
 return z[keep].reset_index(drop=True)
def links(z,scale,same,horizon=None):
 cond=['power','inlet','bar'];norm=z[cond].values/(np.array([25,.5,.3])*scale)
 tree=cKDTree(norm)
 a,b=tree.query_pairs(r=1.,p=np.inf,output_type='ndarray').T
 g=z.g.values;dt=z.day.values[b]-z.day.values[a]
 lo,hi=horizon if horizon is not None else ((7,14) if same else (30,120))
 ok=(dt>=lo)&(dt<=hi)&((g[a]==g[b])==same)
 a=a[ok];b=b[ok]
 dist=((norm[a]-norm[b])**2).sum(1)
 used=np.zeros(len(g),bool);pairs=[]
 for k in np.lexsort((b,a,dist)):
  i,j=a[k],b[k]
  if used[i] or used[j]:continue
  pairs.append((i,j));used[i]=used[j]=True
 i,j=np.asarray(pairs,dtype=int).reshape(-1,2).T
 assert len(np.unique(np.r_[i,j]))==2*len(i)
 assert np.max(abs(norm[i]-norm[j]))<=1.0000001
 diff=z.iloc[j].reset_index(drop=True)-z.iloc[i].reset_index(drop=True)
 diff['left']=g[i];diff['right']=g[j]
 return diff
def run():
 z=blocks();stats=[];counts=[]
 for mode in ['same','different']:
  for scale in [1.,.5]:
   diff=links(z,scale,mode=='same')
   med=diff.groupby(['left','right']).median()
   n=diff.groupby(['left','right']).size()
   ok=n>=5;q=med[ok]
   print(mode,scale,len(diff),len(n),sum(ok),n[ok].sum())
   if not len(q):continue
   counts.append([mode,scale,len(z),z.g.nunique(),len(diff),len(n),len(q),n[ok].sum(),len(set(q.index.get_level_values(0))|set(q.index.get_level_values(1))),sum((q['T']>0)&(q.CP<0)&(q.F>0)),sum((q['T']<0)&(q.CP>0)&(q.F<0))])
   for k in ['power','inlet','bar','day','N','CP','T','F','D']:
    x=q[k].to_numpy()
    stats.append([mode,scale,k,len(x),sum(x>0),sum(x<0),*np.quantile(x,[.25,.5,.75]),np.median(abs(x))])
 for key,rows,header in [('balance',stats,'pairing tolerance signal groups positive negative q25 median q75 median_abs'),('matches',counts,'pairing tolerance candidates segments pairs sets eligible_sets used_pairs distinct_segments higher_TF_lower_CP lower_TF_higher_CP')]:
  t=pd.DataFrame(rows,columns=header.split())
  assert not t.isna().any().any()
  t.to_csv(D/(key+'.csv'),index=False,float_format='%.9f')
if __name__=='__main__':run()

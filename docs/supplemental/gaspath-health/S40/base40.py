from pathlib import Path
import numpy as np,pandas as pd
import cross39 as old
D=Path('reports/s40_codex');R=Path('runs/s40_codex')
def table(k,rows,h):
 a=pd.DataFrame(rows,columns=h.split())
 assert len(a)>0 and np.isfinite(a.select_dtypes('number')).all().all()
 a.to_csv(D/(k+'.csv'),index=False,float_format='%.11g')
def data():
 a=old.data();x=a['base'];y=a['Y'];g=a['g'];t=a['i'];p=a['p']
 b=old.solve(a,x,y);c=y-x@b
 first=np.flatnonzero(t==0);last=np.r_[first[1:],len(g)]
 assert len(first)==75 and np.all(last-first>=50)
 r=np.cumsum(t==0)-1
 end=np.load('runs/s26_codex/aligned.npz')['end']
 assert (np.diff(end)>=1800).all() and (np.diff(end)[np.diff(g)==0]==1800).all()
 assert all(len(np.unique(g[j:k]))==1 for j,k in zip(first,last))
 assert np.array_equal(p[first],np.repeat([0,1,2],[28,17,30]))
 A=np.stack([c[u-48:u].mean(0) for u in first[1:]])
 B=np.stack([c[u:u+48].mean(0) for u in first])
 ix,pr,cal,_=old.evaluation(a)
 assert (r[pr]==r[ix,None]-1).all() and (r[ix-1]==r[ix]).all()
 assert (t[ix]>=49).all()
 diff=c[ix]-A[r[ix]-1];prev=c[ix-1]-A[r[ix]-1]
 limits=old.mark(old.score(prev,diff)[cal],g[ix][cal])
 assert np.allclose(limits,[6.100516859,32.58523649,3.806487982],rtol=1.e-8)
 flag=(old.score(prev,diff)>limits).any(1)
 assert sum(flag[~cal])==3091
 a.update(c=c,first=first,last=last,rank=r,end=end,A=np.vstack([np.zeros(3),A]),B=B,ix=ix,limits=limits,coefs=b)
 return a
def signs(x,limit):
 return ((x[1:]>limit)&(x[:-1]>limit)).astype(int)-((x[1:]<-limit)&(x[:-1]<-limit)).astype(int)
def spells(mask,gap=0):
 i=np.flatnonzero(mask)
 if not len(i):return []
 return np.split(i,np.flatnonzero(np.diff(i)>gap+1)+1)
def by(v,g):
 keys,inv,n=np.unique(g,return_inverse=True,return_counts=True)
 return np.bincount(inv,weights=v)/n
def quant(u,q):return np.quantile(u,q) if len(u) else 0

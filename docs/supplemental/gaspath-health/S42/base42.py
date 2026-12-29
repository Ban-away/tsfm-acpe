from pathlib import Path
import numpy as np,pandas as pd,fcntl,sys,hashlib
D=Path('reports/s42_codex');R=Path('runs/s42_codex')
def table(k,rows,names):
 z=pd.DataFrame(rows,columns=names.split())
 assert len(z) and not np.isinf(z.select_dtypes('number')).any().any()
 z.to_csv(D/(k+'.csv'),index=False,float_format='%.10g',na_rep='')
def guard(name):
 l=(R/(name+'.lock')).open('a');fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB);return l
def save(name,**kw):
 tmp=R/('.'+name+'.npz');np.savez(tmp,**kw);tmp.replace(R/(name+'.npz'))
def data():
 with np.load(R/'data.npz') as a:return dict(a)
def mean(z,g):
 return np.stack([z[g==j].mean(0) for j in np.unique(g)])
def build():
 import base40 as o
 from matched37 import minute
 lock=guard('data')
 if (R/'data.npz').exists():return
 d=o.data();m,X=minute()
 ts=m.index.values.astype('datetime64[s]').astype(int)
 w=np.searchsorted(ts,d['end']-60)[:,None]+np.arange(-29,1)
 assert (ts[w]==d['end'][:,None]+60*np.arange(-30,0)).all() and m.usable.values[w].all()
 assert np.all(m.segment.values[w]==d['g'][:,None]) and (np.diff(w.ravel())>0).all()
 def avg(v):return v[w].reshape(-1,10).mean(1)
 temp=(X(90)+X(94))/2
 z=np.column_stack([avg(X(155)),avg(temp),avg(X(66))])
 y=np.column_stack([sum(avg(X(k)) for k in (220,221,222,223,224,227,228,229))/8,avg(X(262)/np.sqrt((temp+273.15)/288.15)),1000*avg(X(60))])
 ey=abs(y.reshape(-1,3,3).mean(1)-d['Y']).max();ez=abs(z.reshape(-1,3,3).mean(1)-d['Z']).max()
 assert max(ey,ez)<1.e-8
 p=d['p'].repeat(3);g=d['rank'].repeat(3)
 a=z/[1000,10,1]-[5,2.5,100]
 x=np.column_stack([a]+[a[:,j]*a[:,k] for j in range(3) for k in range(j,3)])
 b=o.old.solve(dict(g=g,p=p),x,y);c=y-x@b
 ref=np.stack([c[j:j+36].mean(0) for j in d['first']*3])
 r=c-ref[g]
 # The decision is made at the right boundary of an observed half hour.
 ix=np.flatnonzero((d['i']>=15)&(d['last'][d['rank']]-np.arange(len(d['i']))>=13))
 t=ix*3+2
 h=t[:,None]+np.arange(-47,1);f=t[:,None]+np.arange(1,37)
 sec=ts[w[:,[9,19,29]].ravel()]
 assert np.array_equal(g[h[:,0]],g[t]) and np.array_equal(g[f[:,-1]],g[t])
 assert (sec[h[:,0]]+600*83==sec[f[:,-1]]).all()
 assert np.array_equal(sec[t]+60,d['end'][ix])
 assert (d['first'][g[t]]*3+35<=t).all() and (g[t]==d['rank'][ix]).all()
 Y=np.stack([r[f[:,k:k+6]].mean(1) for k in [0,12,30]],1)
 assert np.isfinite(r).all()
 case=np.load('runs/s21_codex/base.npz')['case'][ix]
 # Future target and feature arrays use separate indices.
 hand=r[h];row=np.column_stack([g[t],p[t]])
 inputs=hand.copy();tr=p[t]==0
 assert np.intersect1d(g[t][tr],g[t][~tr]).size==0
 rows=[]
 for phase in range(3):
  q=p[t]==phase
  assert len(set(g[t][q]))==[28,17,30][phase]
  rows.append([phase,sum(p==phase),sum(q),len(set(g[t][q])),sum(q&d['move'][ix]),sum(q&(d['i'][ix]%28==15)),sum(case&q),ey,ez])
 table('sample',rows,'phase ten_minute windows groups moving disjoint focus response_error condition_error')
 save('data',x=inputs,y=Y,g=g[t],p=p[t],pos=d['i'][ix],move=d['move'][ix],case=case,coef=b,ix=ix)
if __name__=='__main__':build()

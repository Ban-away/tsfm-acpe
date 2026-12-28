"""Audit S21 inputs and construct causal thermal regressors. All clock data remain local."""
from pathlib import Path
import numpy as np,pandas as pd,sys,hashlib,fcntl
D=Path('reports/s30_codex'); R=Path('runs/s30_codex');S=Path('runs/s21_codex')
seeds=(42,123,789)
def guard(name):
 f=(R/(name+'.lock')).open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return f
def write(name,rows,keys):
 x=pd.DataFrame(rows,columns=keys.split());assert len(x)>0 and x.notna().all().all() and np.isfinite(x.select_dtypes('number')).all().all(),name
 tmp=D/(name+'.tmp');x.to_csv(tmp,index=False,float_format='%.10f');tmp.replace(D/(name+'.csv'))
def cache(name,**kw):
 tmp=R/(name+'.tmp.npz');np.savez(tmp,**kw);tmp.replace(R/(name+'.npz'))
def sig(*paths):
 h=hashlib.sha256()
 for p in paths:
  with open(p,'rb') as f:
   for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
 return h.hexdigest()
def by(v,g):return np.stack([v[g==k].mean(0) for k in np.unique(g)])
def ci(v):
 return np.quantile(v[np.random.default_rng(202630).integers(len(v),size=(5000,len(v)))].mean(1),[.025,.975])
def data():return dict(np.load(S/'base.npz'))
def bank(d):
 h=d['h'];train=d['period']==0
 p=h[:,:,0];x=[]
 for tau in (2.,8.,24.):
  a=np.exp(-1/tau);v=p.copy()
  for j in range(1,64):v[:,j]=a*v[:,j-1]+(1-a)*v[:,j]
  lag=p[:,-30:]-v[:,-30:]
  x.extend([lag.mean(1),lag[:,-1],np.mean(abs(lag),1)])
 z=d['z']
 a=np.column_stack([*x,z[:,0]*z[:,1],z[:,0]*z[:,2],z[:,0]**2])
 a=((a-a[train].mean(0))/a[train].std(0).clip(1.e-6)).clip(-6,6)
 return np.column_stack([d['features'],a])
def index(d):
 step=d['step'];g=d['grp'];n=len(g);start=np.arange(n)-step
 ref=np.unique(start)[:,None]+np.arange(48)
 gid=np.searchsorted(np.unique(start),start)
 j=np.flatnonzero(step>=48);prev=j[:,None]+np.arange(-48,0)
 assert (g[prev]==g[j,None]).all() and (g[ref[gid]]==g[:,None]).all()
 assert (ref[gid[j],-1]<j).all() and (step[prev]+np.arange(48,0,-1)==step[j,None]).all()
 return j,prev,ref,gid
def field(d):
 j,prev,ref,gid=index(d);x=bank(d)
 return x,x-x[ref].mean(1)[gid]
def targets(d):return np.flatnonzero((d['step']>=48)&(d['period']>0))
def check():
 lock=guard('prep');d=data();g=d['grp'];p=d['period'];a=d['step']
 b=np.load('runs/sec_v5/base.npz');z=b['x'];y=b['y'];k=d['ids'];q=b['q'][k];tm=b['tm'][k]
 assert np.all(np.diff(tm)>=30) and (np.diff(tm)[a[1:]>0]==30).all()
 assert (g==b['s'][k]).all() and (a[1:]==0).sum()==74
 assert len(np.unique(g))==sum(len(set(g[p==l])) for l in range(3))==75
 assert all(tm[p==l].max()+64<tm[p==l+1].min() for l in (0,1))
 j,prev,ref,gid=index(d);tr=p==0
 m=pd.read_pickle('runs/sec_v4/minmask.pkl')
 u=q[:,None]+np.arange(-63,1)
 assert m.usable.values[u].all() and (m.segment.values[u]==g[:,None]).all()
 assert (np.diff(m.index.to_numpy(dtype='datetime64[m]').astype(int)[u],axis=1)==1).all()
 mx=0.
 for lo in range(0,len(q),2048):
  sl=slice(lo,lo+2048);ix=u[sl];w=ix[:,-30:]
  h=z[ix,1:];temp=(y[w,:1]+y[w,3:]).mean(1)
  mx=max(mx,abs(h-d['h'][sl]).max(),abs(temp-d['temp'][sl]).max(),abs(z[w,1:].mean(1)-d['Z'][sl]).max(),abs(y[w,1:3].mean(1)-d['aux'][sl]).max())
 assert mx<1.e-8
 Y=d['temp'].mean(1);Z=d['Z'];v=(Z-Z[tr].mean(0))/Z[tr].std(0)
 t=np.column_stack([v,Y]);A=np.vstack([(t[g==l]-t[g==l].mean(0))/np.sqrt(sum(g==l)) for l in np.unique(g[tr])])
 B=np.linalg.solve(A[:,:3].T@A[:,:3]+.001*np.eye(3),A[:,:3].T@A[:,3])
 r=Y-v@B;e=r-r[ref].mean(1)[gid]
 assert np.max(abs(e-d['err']))<1.e-7 and np.allclose(B,d['B'])
 h=d['h'];features=np.c_[v,h[:,-1]-Z,h[:,-1]-h[:,-6],h[:,-1]-h[:,-31],np.ptp(h,1)]
 assert np.allclose(((features-features[tr].mean(0))/features[tr].std(0)).clip(-6,6),d['features'])
 assert np.allclose(np.ptp(h[:,-30:,0],axis=1)>=50,d['move'])
 rows=[]
 for l in range(3):
  b=p==l;after=b&(a>=48);ok=b&(a>48)
  rows.append([l,len(set(g[b])),sum(b),sum(after),sum(ok),sum(ok&d['move']),sum(ok&d['case']),mx,abs(e[b]-d['err'][b]).max()])
 write('cohort',rows,'fold runs endpoints scoring consecutive moving event input_diff reference_diff')
 assert np.isfinite(bank(d)).all()
 print('PASS data',rows,flush=True)
if __name__=='__main__':check()

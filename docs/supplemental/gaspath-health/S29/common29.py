"""One source clock, frozen split and equal-run summary."""
from model28 import load,solve,signals,center,bank,atomic,Path,np,pd,sys,hashlib,fcntl
from evaluate28 import block,save as old_save,by,quantile
D=Path('reports/s29_codex');R=Path('runs/s29_codex');O=Path('runs/s28_codex')
seeds=(42,123,789)
def guard(k):
 z=(R/(k+'.lock')).open('a');fcntl.flock(z,fcntl.LOCK_EX|fcntl.LOCK_NB);return z
def write(name,rows,keys):
 df=pd.DataFrame(rows,columns=keys.split())
 assert len(df)>0 and df.notna().all().all() and np.isfinite(df.select_dtypes('number')).all().all(),name
 dst=D/(name+'.csv');tmp=dst.with_suffix('.tmp')
 df.to_csv(tmp,index=False,float_format='%.10f');tmp.replace(dst)
def signature(*paths):
 a=hashlib.sha256()
 for p in paths:
  with Path(p).open('rb') as f:
   for b in iter(lambda:f.read(1<<20),b''):a.update(b)
 return a.hexdigest()
def ci(v):
 return np.quantile(v[np.random.default_rng(202629).integers(len(v),size=(5000,len(v)))].mean(1),[.025,.975])
def distance(t,ref):
 j=np.searchsorted(ref,t)
 return np.minimum(abs(ref[(j-1).clip(0)]-t),abs(t-ref[j.clip(max=len(ref)-1)]))
def dataset():
 w,g,f,t=load();q=np.load(R/'grid.npz')
 assert np.intersect1d(g[f<2],q['g']).size==0 and np.all(q['t'][:-1]<q['t'][1:])
 sel=q['gap']>0
 gg=np.r_[g,q['g'][sel]];ff=np.r_[f,np.full(sel.sum(),3)];tt=np.r_[t,q['t'][sel]]
 assert len(np.unique(tt))==len(tt)
 return np.concatenate([w,q['w'][sel]]),gg,ff,tt
def slices(g,f,t):
 z=np.load(R/'grid.npz');order=np.argsort(t)
 ix=order[np.searchsorted(t[order],z['t'])]
 assert (t[ix]==z['t']).all() and (g[ix]==z['g']).all()
 return {'cal':np.flatnonzero(f==1),'late':np.flatnonzero(f==2),'grid':ix,'separate':ix[z['gap']>=160]}
def make_grid():
 from data23 import full
 lock=guard('grid');w,g,f,t=load()
 m=pd.read_pickle('runs/sec_v4/minmask.pkl')
 tm=m.index.to_numpy(dtype='datetime64[m]').astype(int)
 val=m.usable.to_numpy();r=m.segment.to_numpy()
 roots=sorted(Path('runs/s23_codex/monthly').glob('??????.npy'))
 rows=[];items=[];allsets=[]
 for j,path in enumerate(roots):
  if int(path.stem)<202401:continue
  x=np.load(path,mmap_mode='r')
  # Local-time clock anchored at half hours. Fixed windows do not cross a calendar month.
  start=np.arange(((int(x[0,0])+1799)//1800)*1800,int(x[-1,0])+1,1800)
  tt=x[:,0].astype(int)
  ids=np.searchsorted(tt,start)
  exist=tt[ids]==start
  b=x[np.minimum(ids[:,None]+np.arange(160),len(tt)-1)]
  complete=(b[:,:,0]==start[:,None]+np.arange(160)).all(1)
  valid=np.isfinite(b).all((1,2))&(b[:,:,2]>=1200).all(1)&(b[:,:,5]>=10000).all(1)&(b[:,:,10]>=7000).all(1)
  ix=np.searchsorted(tm,b[:,:,0]//60);assert (tm[ix]==b[:,:,0]//60).all()
  ok=complete&valid&val[ix].all(1)&(r[ix]==r[ix[:,:1]]).all(1)
  allsets.append([len(x),len(start),exist.sum(),complete.sum(),(complete&valid).sum(),ok.sum()])
  if not ok.any():continue
  T=start[ok]+64;W=full(b[ok]);W[:,:,0]=0
  items.append((W,T,r[ix[ok,0]]))
 W,T,G=[np.concatenate(z) for z in zip(*items)]
 assert (np.diff(T)>=1800).all() and np.intersect1d(G,g[f<2]).size==0
 gap=distance(T,t);same=gap==0
 assert np.array_equal(W[same],w[np.searchsorted(t,T[same])])
 amp=abs(W[:,-8:,1].mean(1)-W[:,56:64,1].mean(1))
 write('coverage',[[*np.sum(allsets,0),len(set(G)),same.sum(),sum(gap>=160),sum(amp<60),sum(amp>600)]],'records span_slots observed complete finite_load qualified groups shared disjoint smaller larger')
 atomic(R/'grid.npz',w=W,t=T,g=G,gap=gap)
 print('complete grid',len(W),len(np.unique(G)))
if __name__=='__main__':make_grid()

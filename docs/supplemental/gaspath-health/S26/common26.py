from pathlib import Path
import numpy as np,pandas as pd,os,sys,hashlib,fcntl
D=Path('reports/s26_codex'); R=Path('runs/s26_codex');S=Path('runs/s21_codex')
def lock(label):
 f=(R/(label+'.lock')).open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return f
def save(p,**kw):
 tmp=p.with_suffix('.tmp.npz');np.savez(tmp,**kw);tmp.replace(p)
def write(key,rows,keys):
 df=pd.DataFrame(rows,columns=keys.split())
 assert len(df) and df.notna().all().all(),key
 tmp=D/(key+'.tmp');df.to_csv(tmp,index=False,float_format='%.8f');tmp.replace(D/(key+'.csv'))
def by(x,g):return np.stack([x[g==k].mean(0) for k in np.unique(g)])
def interval(z):
 j=np.random.default_rng(202626).integers(len(z),size=(5000,len(z)))
 return np.quantile(z[j].mean(1),[.025,.975])
def data():
 return dict(np.load(S/'base.npz'))
def sig(*paths):
 h=hashlib.sha256()
 for p in paths:
  with open(p,'rb') as f:
   for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
 return h.hexdigest()
def prep():
 guard=lock('prep')
 from data23 import full
 target=R/'aligned.npz';source=S/'base.npz'
 key=sig(__file__,source,Path('reports/s23_codex/data23.py'))
 if target.exists():
  assert np.load(target)['sig']==key;print('cached');return
 a=data();g=a['grp'];f=a['period'];n=len(g)
 q=np.load('runs/sec_v5/base.npz')['q'][a['ids']]
 m=pd.read_pickle('runs/sec_v4/minmask.pkl')
 assert np.all(m.segment.values[q]==g)
 end=m.index.to_numpy(dtype='datetime64[s]').astype(int)[q]+60
 assert (np.diff(end)>=1800).all() and (np.diff(end)[a['step'][1:]>0]==1800).all()
 assert sum(len(set(g[f==p])) for p in range(3))==len(set(g))==75
 starts=end[:,None]-1760+160*np.arange(11)
 tm=np.concatenate([np.zeros((n,11,1)),np.full((n,11,1),-np.inf)],2)
 paths=sorted(Path('runs/s23_codex/monthly').glob('??????.npy'))
 W=np.zeros((n,160,19));t=np.zeros(n,dtype=int);power=np.full(n,-np.inf)
 for h,path in enumerate(paths):
  x=np.load(path,mmap_mode='r')
  pick=np.flatnonzero((end-1>=x[0,0])&(end-1<=x[-1,0]+60))
  if not len(pick):continue
  if h:
   tail=np.load(paths[h-1],mmap_mode='r')[-1800:]
   x=np.concatenate([tail,x])
  time=x[:,0].astype(int)
  for off in range(0,len(pick),96):
   ix=pick[off:off+96];start=starts[ix];u=np.searchsorted(time,start)
   block=x[(u[...,None]+np.arange(160)).clip(0,len(x)-1)]
   ok=(np.all(block[:,:,:,0]==start[:,:,None]+np.arange(160),2)&np.isfinite(block).all((2,3))&(block[:,:,:,2]>=1200).all(2)&(block[:,:,:,5]>=10000).all(2)&(block[:,:,:,10]>=7000).all(2))
   score=abs(block[:,:,-8:,2].mean(2)-block[:,:,56:64,2].mean(2))
   score[~ok]=-np.inf
   k=score.argmax(1);m0=np.arange(len(ix))
   power[ix]=score[m0,k];t[ix]=start[m0,k]+64;W[ix]=block[m0,k]
   tm[ix,:,0]=ok;tm[ix,:,1]=score
 i=np.flatnonzero(np.isfinite(power));w=full(W[i]);w[:,:,0]=0
 assert (t[i]+96<=end[i]).all() and (t[i]-64>=end[i]-1800).all() and (np.diff(t[i])>=160).all()
 sec=np.searchsorted(m.index.to_numpy(dtype='datetime64[m]').astype(int),(t[i,None]+np.arange(-64,96))//60)
 assert np.all(m.usable.values[sec]) and np.all(m.segment.values[sec]==g[i,None])
 assert np.all(np.isfinite(w)) and len(i)>n*.8
 assert np.array_equal(np.searchsorted(np.array(['2023','2024'],dtype='datetime64[s]').astype(int),t[i],side='right'),f[i])
 rows=[]
 for p in range(3):
  b=i[f[i]==p];rows.append([p,(f==p).sum(),len(b),len(set(g[b])),int(tm[f==p,:,0].sum()),sum(power[b]>=60),sum(power[b]>600)])
 write('alignment',rows,'fold candidates aligned groups usable_blocks changing over600')
 save(target,sig=key,i=i,t=t[i],end=end,w=w,power=power[i],f=f[i],g=g[i])
 print(rows)
if __name__=='__main__':prep()

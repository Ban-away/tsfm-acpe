from stage34 import *
def main():
 h=lock('data')
 if (R/'sample.npz').exists():raise RuntimeError('already extracted')
 a=np.load('runs/s26_codex/aligned.npz');o=np.load('runs/s32_codex/input.npz')
 p=a['f'];n=len(p);i=np.r_[np.arange(n),np.flatnonzero(p==2)]
 g=a['g'][i];end=a['end'][a['i'][i]];p=np.r_[p,np.full(len(i)-n,3)]
 assert len(set(g[p==0])&set(g[p>0]))==len(set(g[p==1])&set(g[p>1]))==0
 paths=sorted(Path('runs/s23_codex/monthly').glob('??????.npy'))
 found=np.zeros(len(i),bool);full=np.zeros_like(found)
 W=np.zeros((len(i),416,2));at=np.zeros(len(i),dtype='int64')
 for num,path in enumerate(paths):
  x=np.load(path,mmap_mode='r')
  pick=np.flatnonzero((end-1>=x[0,0])&(end-1<=x[-1,0]+60))
  if not len(pick):continue
  if num:x=np.concatenate([np.load(paths[num-1],mmap_mode='r')[-2400:],x])
  time=x[:,0].astype(int)
  def read(start,L):
   u=np.searchsorted(time,start)
   b=x[(u[...,None]+np.arange(L)).clip(0,len(x)-1)]
   ok=(b[...,0]==start[...,None]+np.arange(L))&np.isfinite(b).all(-1)&(b[...,2]>=1200)&(b[...,5]>=10000)&(b[...,10]>=7000)
   return b,ok.all(-1)
  for off in range(0,len(pick),96):
   ix=pick[off:off+96];start=end[ix,None]-1760+160*np.arange(11)
   b,ok=read(start,160)
   score=abs(b[:,:,-8:,2].mean(2)-b[:,:,56:64,2].mean(2));score[~ok]=-np.inf
   ix0=np.arange(len(ix));order=np.argsort(-score,kind='stable')
   assert np.all(start[ix0,order[:,0]]+64==a['t'][i[ix]])
   rank=order[ix0,3*(p[ix]==3).astype(int)]
   at[ix]=start[ix0,rank]+64
   z0=b[ix0,rank,:,-8:].mean(2)
   ref=ix<n
   assert np.max(abs(z0[ref,-16:].mean(1)-z0[ref,56:64].mean(1)-o['y'][ix[ref]]),initial=0)<1.e-6
   assert np.max(abs(score[ix0,rank][ref]-abs(o['dp'][ix[ref]])),initial=0)<1.e-6
   found[ix]=ok[ix0,rank]
   u,valid=read(at[ix]-320,416);full[ix]=valid
   W[ix,:,0]=u[:,:,2];W[ix,:,1]=u[:,:,-8:].mean(2)
 assert found[:n].all() and (abs(at[n:]-at[i[n:]])>=160).all()
 M=pd.read_pickle('runs/sec_v4/minmask.pkl')
 minute=M.index.to_numpy(dtype='datetime64[m]').astype(int)
 times=(at[:,None]+np.arange(-320,96,60))//60
 times=np.c_[times,(at+95)//60]
 pos=np.searchsorted(minute,times).clip(0,len(M)-1)
 good=(minute[pos]==times)&(M.segment.values[pos]==g[:,None])&M.usable.values[pos]
 valid=found&full&good.all(1)
 y=W[:,-16:,1].mean(1)-W[:,312:320,1].mean(1)
 dp=W[:,-8:,0].mean(1)-W[:,312:320,0].mean(1)
 m=valid[:n]
 print('full-gap mismatch, usable y err, usable dp err',sum((abs(y[:n]-o['y'])>1e-6)&~m),abs(y[:n]-o['y'])[m].max(),abs(dp[:n]-o['dp'])[m].max())
 assert np.max(abs(y[:n]-o['y'])[m])<1e-6 and np.max(abs(dp[:n]-o['dp'])[m])<1e-6
 assert (np.diff(np.sort(at[valid]))>=160).all()
 rows=[]
 for group in range(4):
  m=p==group;q=m&valid
  rows.append([group,m.sum(),sum(m&found),sum(m&found&full),q.sum(),len(set(g[q])),sum(q&(dp>=60)),sum(q&(dp<=-60))])
 write('coverage',rows,'phase initial found seconds usable groups up down')
 z=W[valid].copy()
 a0=history(z[:64]);test=z[:64].copy();test[:,320:,1]+=500
 assert np.array_equal(a0,history(test))
 test[:,:,1]+=50;err=abs(history(test)-a0).max();assert err<1e-8
 write('inputcheck',[[err,abs(y[:n]-o['y'])[valid[:n]].max(),abs(dp[:n]-o['dp'])[valid[:n]].max(),np.diff(np.sort(at[valid])).min()]],'shift yerr perr min_gap')
 z[:,320:,1]=0
 save('sample',w=z,ix=np.flatnonzero(valid),g=g[valid],p=p[valid],dp=dp[valid],y=y[valid])
 print('complete',rows)
if __name__=='__main__':main()

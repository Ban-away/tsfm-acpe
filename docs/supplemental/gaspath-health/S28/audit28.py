from model28 import *
from data23 import full
def run():
 w,g,f,t=load();m=pd.read_pickle('runs/sec_v4/minmask.pkl')
 paths=sorted(Path('runs/s23_codex/monthly').glob('??????.npy'))
 used=np.zeros(len(t),int);err=0.;length=0;rows=[]
 for j,path in enumerate(paths):
  a=np.load(path,mmap_mode='r')
  length+=len(a);k=np.flatnonzero((t>=a[0,0])&(t<=a[-1,0]))
  if not len(k):continue
  # Read only relevant time slices of each source cache.
  idx=np.searchsorted(a[:,0],t[k])[:,None]+np.arange(-64,96)
  b=a[idx.clip(0,len(a)-1)].copy()
  if idx.min()<0:
   assert j>0;b[idx<0]=np.load(paths[j-1],mmap_mode='r')[idx[idx<0]]
  if idx.max()>=len(a):
   flag=idx>=len(a);b[flag]=np.load(paths[j+1],mmap_mode='r')[idx[flag]-len(a)]
  assert np.array_equal(b[:,:,0],t[k,None]+np.arange(-64,96))
  u=full(b);u[:,:,0]=0
  err=max(err,abs(u-w[k]).max());used[k]+=1
  assert np.isfinite(b).all() and (b[:,:,2]>=1200).all() and (b[:,:,5]>=10000).all() and (b[:,:,10]>=7000).all()
  tm=m.index.to_numpy(dtype='datetime64[m]').astype(int)
  i=np.searchsorted(tm,b[:,:,0].astype(int)//60)
  assert (tm[i]==b[:,:,0]//60).all() and m.usable.values[i].all() and (g[k,None]==m.segment.values[i]).all()
 assert np.all(used==1) and err<1e-8
 for k in range(3):
  b=w[f==k];p=b[:,:,1];x,y=signals(b)
  amp=p[:,-8:].mean(1)-p[:,56:64].mean(1)
  assert (abs(amp)>=60).all() and (abs(amp)<=600).all()
  rows.append([k,len(b),len(set(g[f==k])),int(sum(amp>0)),np.median(abs(amp)),np.median(np.std(p[:,:64],axis=1)),np.median(abs(center(y)[:,-16:,0].mean(1))),np.median(abs(center(y)[:,-16:,1:].mean(1))),np.max(abs(y[:,:,1:]+y[:,:,:1]-b[:,:,-8:]))])
 pd.DataFrame(rows,columns='fold windows groups increasing median_change history_std mean_increment spatial_increment roundtrip'.split()).to_csv(D/'profile.csv',index=False)
 pd.DataFrame([[len(paths),length,len(t),len(t)*160,err,np.min(np.diff(t))]],columns='months source_rows windows checked_seconds max_error minimum_gap'.split()).to_csv(D/'audit.csv',index=False)
 print('COMPLETE',length,err)
if __name__=='__main__':run()

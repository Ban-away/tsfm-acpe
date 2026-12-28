from data23 import *
def main():
 guard=lock('gap')
 m=pd.read_pickle('runs/sec_v4/minmask.pkl')
 p=sorted((R/'monthly').glob('??????.npy'));tm=m.index.to_numpy(dtype='datetime64[m]').astype(int)
 usable=m.usable.to_numpy();runs=m.segment.to_numpy()
 rows=[];data=[];last=-np.inf
 # Include even dissimilar command regimes. Align windows to the continuous usable clock, not the command.
 for j,path in enumerate(p):
  x=np.load(path,mmap_mode='r')
  if j:x=np.concatenate([np.load(p[j-1],mmap_mode='r')[-160:],x]);lo=160
  else:lo=0
  ts=x[:,0].astype(int);idx=np.searchsorted(tm,ts//60)
  g=runs[idx];v=usable[idx]&np.isfinite(x).all(1)&(x[:,2]>=1200)&(x[:,5]>=10000)&(x[:,10]>=7000)
  c=np.r_[True,(np.diff(ts)!=1)|(np.diff(g)!=0)|~v[:-1]|~v[1:]]
  starts=np.flatnonzero(c&v);ends=np.flatnonzero(np.r_[c[1:],True]&v)+1
  assert len(starts)==len(ends)
  a=[]
  for s,e in zip(starts[ends-starts>=160],ends[ends-starts>=160]):
   s=max(s,np.searchsorted(ts,last+160))
   if s+160>e:continue
   ix=np.arange(s,e-159,160)
   a.append(ix);last=ts[ix[-1]]
  if not a:continue
  i=np.concatenate(a)
  assert (i+159>=lo).all()
  ix=i[:,None]+np.arange(160)
  # Mean realised power at the end versus the pre-interval, both 8s. This is post hoc stratification.
  drift=x[ix[:,-8:],2].mean(1)-x[ix[:,56:64],2].mean(1)
  gap=np.mean(abs(x[ix[:,56:64],1]-x[ix[:,56:64],2]),1)>100
  move=(abs(drift)>=60)&(abs(drift)<=600)
  for off in [0,1]:
   use=gap==off
   rows.append([int(period(ts[i[0]+64])),off,sum(use),sum(use&move),sum(use&(abs(drift)>600))])
  if move.any():
   xx=full(x[ix[move]])
   xx[:,:,0]=0
   data.append(dict(t=ts[i[move]+64],w=xx,g=g[i[move]],off=gap[move]))
 q=pd.DataFrame(rows,columns='fold unreliable windows dynamic above_range'.split()).groupby(['fold','unreliable']).sum()
 print(q.to_string());q.to_csv(D/'actual_support.csv')
 out={k:np.concatenate([z[k] for z in data]) for k in data[0]};out['f']=period(out['t'])
 assert np.min(np.diff(out['t']))>=160
 assert len(set(out['g']))==sum(len(set(out['g'][out['f']==j])) for j in range(3))
 atomic(R/'actual.npz',**out)
 print('COMPLETE',len(out['t']))
if __name__=='__main__':main()

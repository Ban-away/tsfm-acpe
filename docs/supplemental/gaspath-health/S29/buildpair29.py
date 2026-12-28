"""Reconstruct selected pairs from on-server monthly aggregates. Check all repeat keys."""
from anchor29 import feature
from data23 import full
from common29 import *
def main():
 lock=guard('pairprep')
 a=dict(np.load(R/'pair_index.npz'));ix=a['t'][:,None]+np.array([-320,0])
 t=ix.ravel()+64;assert np.min(np.diff(t))>=160
 buf=np.lib.format.open_memmap(R/'pair_temp.npy',mode='w+',dtype='float64',shape=(len(t),160,19))
 used=np.zeros(len(t),int)
 for file in sorted(Path('runs/s23_codex/monthly').glob('??????.npy')):
  z=np.load(file,mmap_mode='r')
  i=np.flatnonzero((t>=z[0,0])&(t<=z[-1,0]))
  if not len(i):continue
  j=np.searchsorted(z[:,0],t[i]);b=z[j[:,None]+np.arange(-64,96)]
  assert np.array_equal(b[:,:,0],t[i,None]+np.arange(-64,96))
  w=full(b);w[:,:,0]=0
  buf[i]=w;used[i]+=1
 assert np.all(used==1)
 buf.flush()
 for j in range(0,len(t),2048):
  q=buf[j:j+2048]
  assert np.max(abs(feature(q[0::2],q[1::2])-a['h'][j//2:j//2+1024]))<1.e-7
 w,g,f,t0=dataset()
 for u in range(3):
  assert np.intersect1d(g[(f<3)&(f!=u)],a['g'][a['f']==u]).size==0
 q=np.unique(t0);shared,i,j=np.intersect1d(t,t0,return_indices=True)
 assert len(shared)>=17598
 for k in range(0,len(i),512):assert np.array_equal(buf[i[k:k+512]],w[j[k:k+512]])
 k=np.ones(len(t),bool);k[i]=False
 assert np.array_equal(np.repeat(a['g'],2)[i],g[j])
 del buf
 (R/'pair_temp.npy').replace(R/'pair_samples.npy')
 atomic(R/'pair_jobs.npz',t=t,i=i,j=j,new=np.flatnonzero(k))
 print('COMPLETE build pair',len(t),len(shared),k.sum())
if __name__=='__main__':main()

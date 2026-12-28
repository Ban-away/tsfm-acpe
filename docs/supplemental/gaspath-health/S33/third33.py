
from core33 import *
from base32 import inputs
def full(x):
 y=x[:,:,-8:]
 return np.concatenate([x[:,:,1:7],x[:,:,7:9].mean(2,keepdims=True),x[:,:,9:11],y.mean(2,keepdims=True),np.sort(y,axis=2)[:,:,1:-1].mean(2,keepdims=True),y],2)
def main():
 h=lock('replicate')
 if (R/'third.npz').exists():raise RuntimeError('already extracted')
 a=np.load(A/'aligned.npz')
 post=a['f']==2;end=a['end'][a['i'][post]];n=len(end);g=a['g'][post]
 original=a['t'][post];top=a['power'][post]
 starts=end[:,None]-1760+160*np.arange(11)
 paths=sorted(Path('runs/s23_codex/monthly').glob('??????.npy'))
 W=np.zeros((n,160,19));t=np.zeros(n,dtype=int);power=np.full(n,-np.inf)
 second=np.load(S/'secondary.npz');prior=np.zeros(n,dtype=int)
 checked=np.zeros(n,int);ranks=np.zeros((n,11));prior_check=np.zeros_like(second["x"]);prior_dp=np.zeros(n);prior_y=np.zeros(n)
 for h0,path in enumerate(paths):
  x=np.load(path,mmap_mode='r')
  pick=np.flatnonzero((end-1>=x[0,0])&(end-1<=x[-1,0]+60))
  if not len(pick):continue
  if h0:
   tail=np.load(paths[h0-1],mmap_mode='r')[-1800:]
   x=np.concatenate([tail,x])
  time=x[:,0].astype(int)
  for off in range(0,len(pick),96):
   ix=pick[off:off+96];start=starts[ix];u=np.searchsorted(time,start)
   block=x[(u[...,None]+np.arange(160)).clip(0,len(x)-1)]
   ok=(np.all(block[:,:,:,0]==start[:,:,None]+np.arange(160),2)&np.isfinite(block).all((2,3))&(block[:,:,:,2]>=1200).all(2)&(block[:,:,:,5]>=10000).all(2)&(block[:,:,:,10]>=7000).all(2))
   score=abs(block[:,:,-8:,2].mean(2)-block[:,:,56:64,2].mean(2))
   score[~ok]=-np.inf
   k=score.argmax(1);m0=np.arange(len(ix))
   assert np.all(original[ix]==start[m0,k]+64) and np.allclose(top[ix],score[m0,k])
   checked[ix]+=1;ranks[ix]=score
   score[m0,k]=-np.inf;k=score.argmax(1)
   prior_dp[ix]=score[m0,k]
   prior[ix]=start[m0,k]+64
   prior_check[ix],prior_y[ix]=inputs(full(block[m0,k]))
   score[m0,k]=-np.inf;k=score.argmax(1)
   power[ix]=score[m0,k];t[ix]=start[m0,k]+64;W[ix]=block[m0,k]
 assert checked.all()
 print('duplicated, final dp, inputs, y',sum(checked>1),abs(abs(second['dp'])-prior_dp).max(),abs(prior_check-second['x']).max(),abs(prior_y-second['y']).max())
 assert np.allclose(prior_dp,abs(second['dp'])) and np.array_equal(prior_check,second['x']) and np.allclose(prior_y,second['y'])
 write('alignment',[[len(checked),sum(checked>1),abs(prior_check-second['x']).max(),abs(prior_y-second['y']).max()]],'halfhours duplicate_candidates max_input_diff max_output_diff')
 i=np.isfinite(power);w=full(W[i]);x,y=inputs(w)
 assert (abs(t[i]-original[i])>=160).all() and (np.diff(np.sort(np.r_[t[i],prior,original]))>=160).all()
 M=pd.read_pickle('runs/sec_v4/minmask.pkl')
 u=M.index.to_numpy(dtype='datetime64[m]').astype(int)
 times=(t[i,None]+np.arange(-64,96))//60;ix=np.searchsorted(u,times)
 assert (u[ix]==times).all() and (M.segment.values[ix]==g[i,None]).all() and M.usable.values[ix].all()
 dp=x[:,-8:,0].mean(1);assert np.allclose(abs(dp),power[i])
 save('third',x=x.astype('f'),y=y,g=g[i],dp=dp)
 write('third',[[n,i.sum(),len(set(g[i])),sum(abs(dp)>=60),sum(dp>=60),sum(dp<=-60)]],'first second groups moving up down')
 print('complete')
if __name__=='__main__':main()

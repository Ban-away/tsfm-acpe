"""Aligned load histories, with two differently filtered power keys inside all group layers."""
from common26 import *
from net23 import model,infer,torch,make
from base22 import smooth
import time
NAMES=['power','triple','dual','reverse']
@torch.no_grad()
def emit(m,w,mode):
 if mode in NAMES[:2]:return infer(m,w,mode)[0]
 base=make(w,True)
 # Agent of change is observed power. Filter only from past values; no phase advance.
 lag=smooth(w[:,:,1],16);lag-=lag[:,56:64].mean(1,keepdims=True)
 a=np.concatenate([base[:,:,:1],lag[:,:,None],base[:,:,1:]],2)
 n,t,c=a.shape;k=(t-64)//16
 x=torch.as_tensor(a.transpose(0,2,1).copy(),device='cuda',dtype=torch.float32).reshape(n*c,-1)
 assert torch.isfinite(x[:,:64]).all() and torch.isnan(x.reshape(n,c,t)[:,2:,64:]).all()
 ids=torch.arange(n,device='cuda').repeat_interleave(c)
 # Keep the sum of the two prior masses at 3. No hard mask within a sample.
 mass=np.array([.5,.5,.8,.8]+[.2]*9)
 if mode=='reverse':mass=1-mass
 bias=torch.tensor(np.log(3*np.column_stack([mass,1-mass])),dtype=x.dtype,device='cuda').repeat(n,1)
 fn=m.encoder._construct_and_invert_group_time_mask
 def add(*args,**kw):
  v=fn(*args,**kw)
  assert v.shape[-1]==n*c and v.shape[-2]==n*c
  for key in range(2):v[:,:,:,key::c]+=bias[None,None,:,key:key+1]
  return v
 m.encoder._construct_and_invert_group_time_mask=add
 try:
  z=m(context=x[:,:64],group_ids=ids,num_output_patches=k,future_covariates=x[:,64:]).quantile_preds
 finally:m.encoder._construct_and_invert_group_time_mask=fn
 y=z[:,list(m.chronos_config.quantiles).index(.5),-16:].mean(1).reshape(n,c)[:,2:].cpu().numpy()
 y[:,3:]-=y[:,3:].mean(1,keepdims=True)
 assert np.isfinite(y).all()
 return y
def reuse(w,t):
 # Only identical windows for prior S23/S24 modes, matched by time and actual model inputs.
 a=np.load('runs/s23_codex/actual.npz')
 _,i,j=np.intersect1d(t,a['t'],return_indices=True)
 if len(i):
  u=a['w'][j]
  assert np.allclose(make(u,True),make(w[i],True),equal_nan=True,rtol=0,atol=1e-8)
 return i,j
def worker(card):
 guard=lock('net'+str(card));start=time.time()
 src=R/'aligned.npz';d=np.load(src);w=d['w'][card::2].copy();t=d['t'][card::2]
 assert len(t)==len(w)
 key=sig(__file__,Path('reports/s23_codex/net23.py'),Path('reports/s22_codex/net22.py'))+str(d['sig'])
 m=model();print(torch.cuda.get_device_name(),len(t))
 i,j=reuse(w,t);rows=[]
 for mode in ['dual','triple','power','reverse']:
  for k in (6,2):
   stem=mode+str(k)+'_'+str(card);path=R/(stem+'.npz');h=64+k*16
   if path.exists():
    a=np.load(path);assert str(a['key'])==key and np.array_equal(a['t'],t);rows.append(a['row'].tolist());print('cached',stem);continue
   v=np.full((len(w),11),np.nan);reuse_n=0
   if mode in NAMES[:2] and len(i):
    folder=Path('runs/s23_codex' if mode=='triple' else 'runs/s24_codex')
    for num in (0,1):
     prior=np.load(folder/('actual%d_%d.npz'%(num,k)));b=j%2==num
     assert np.array_equal(t[i[b]],prior['t'][j[b]//2]);v[i[b]]=prior['v'][j[b]//2]
    reuse_n=len(i)
   todo=np.flatnonzero(~np.isfinite(v[:,0]))
   probe=w[:8,:h].copy();z=emit(m,probe,mode);probe[:,64:,2:]+=35
   err=abs(emit(m,probe,mode)-z).max();assert err<1e-5
   probe[1:,:,1]+=330.;diff=abs(emit(m,probe,mode)[0]-z[0]).max();assert diff<1e-4
   for a in range(0,len(todo),24):
    b=todo[a:a+24];v[b]=emit(m,w[b,:h],mode)
    if a%4800==0:print(stem,a,len(todo),round(time.time()-start))
   assert np.isfinite(v).all() and abs(v[:,3:].sum(1)).max()<1e-4
   row=[card,NAMES.index(mode),k,len(w),reuse_n,len(todo),err,diff]
   save(path,v=v,t=t,row=row,key=key);rows.append(row);print('saved',stem,round(time.time()-start))
 write('device'+str(card),rows,'worker mode block samples reused fresh hidden_response_error cross_sample_error')
 print('COMPLETE',card)
if __name__=='__main__':worker(int(sys.argv[1]))

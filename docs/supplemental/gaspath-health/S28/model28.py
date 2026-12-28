from net23 import model,torch
from data23 import atomic,channels,Path,np,pd,sys,hashlib,fcntl
from scipy.signal import lfilter
D=Path('reports/s28_codex');R=Path('runs/s28_codex')
src=Path('runs/s23_codex/actual.npz')
def center(x):return x-x[:,56:64].mean(1,keepdims=True)
def load():
 a=dict(np.load(src));w,g,f=[a[k] for k in ['w','g','f']]
 assert np.min(np.diff(a['t']))>=160 and np.array_equal(np.bincount(f),[1784,1519,13210])
 assert len(set(g))==sum(len(set(g[f==i])) for i in range(3))
 return w,g,f,a['t']
def state(x,t):
 a=np.exp(-1/t)
 return x[:,:1]+lfilter([1-a],[1,-a],x-x[:,:1],axis=1)
def signals(w):
 c=channels(w);x=np.concatenate([w[:,:,1:2],c[:,:,:2]],-1)
 return x,c[:,:,2:]
def bank(x):
 return center(np.concatenate([x]+[state(x,t) for t in (4,16,48)],-1))
def solve(x,y,g):
 # Each run has the same total weight. Regress block averages only on the fitting period.
 def blocks(v):return v[:,64:].reshape(len(v),6,16,-1).mean(2).reshape(len(v)*6,-1)
 Z=blocks(x);v=blocks(center(y));_,u,n=np.unique(g,return_inverse=True,return_counts=True)
 wt=np.repeat(1/n[u],6);wt/=wt.sum()
 sd=np.sqrt(wt@(Z**2)).clip(1e-6);Z=Z/sd
 m=Z.T*wt
 return np.linalg.solve(m@Z+.005*np.eye(Z.shape[1]),m@v)/sd[:,None]
def fit(w,g,f):
 i=f==0;x,y=signals(w[i]);return solve(bank(x),y,g[i])
def prepare(w,mode,B):
 x,y=signals(w);inc=np.zeros_like(y);y=center(y)
 if mode=='history':u=x[:,:,1:].copy();u[:,64:]=np.nan
 elif mode=='load':u=x[:,:,:1]
 elif mode=='shaft':u=x[:,:,1:]
 elif mode=='coupled':u=x
 elif mode=='lag9':
  u=x.copy();u[:,:,1:]=x[:,np.maximum(0,np.arange(len(x[0]))-9),1:]
 elif mode=='actuator':u=w[:,:,[1,2,3]]
 elif mode=='split':
  s,m,r=[state(x,t) for t in (4,16,48)]
  u=np.concatenate([x-s,s-m,m-r,r],-1)
 elif mode=='residual':
  u=x;inc=bank(x)@B;y=y-inc
 elif mode=='native':u=x.copy();u[:,64:,1:]=np.nan
 else:raise KeyError(mode)
 y[:,64:]=np.nan
 return np.concatenate([center(u),y],-1),inc
@torch.inference_mode()
def predict(net,w,mode,B):
 z,b=prepare(w,mode,B)
 N,t,width=z.shape;k=(t-64)//16
 x=torch.as_tensor(z.transpose(0,2,1).copy(),dtype=torch.float32,device='cuda').reshape(N*width,t)
 ids=torch.arange(N,device='cuda').repeat_interleave(width)
 out=net(context=x[:,:64],group_ids=ids,num_output_patches=k,future_covariates=x[:,64:]).quantile_preds
 v=out[:,list(net.chronos_config.quantiles).index(.5),-16:].mean(1).reshape(N,width)[:,-9:].cpu().numpy()+b[:,-16:].mean(1)
 v[:,1:]-=v[:,1:].mean(-1,keepdims=True)
 return v
def native(t):
 base=np.empty((len(t),2,9))
 for i,k in enumerate([2,6]):
  for c in range(2):
   z=np.load('runs/s24_codex/actual%d_%d.npz'%(c,k));assert np.array_equal(t[c::2],z['t'])
   base[c::2,i]=z['v'][:,2:]
 return base
def jobs():return ['coupled','lag9','residual','split','load','history','actuator','shaft']
def key():
 h=hashlib.sha256()
 for p in (D/'model28.py',D/'protocol.md',Path('models/chronos-2/config.json'),src):
  with p.open('rb') as u:
   for chunk in iter(lambda:u.read(1<<20),b''):h.update(chunk)
 return h.hexdigest()
def main(card):
 lock=(R/f'card{card}.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 w,g,f,t=load();B=fit(w,g,f);net=model();sig=key();v=native(t)
 err=max(abs(predict(net,w[:16,:64+h],'native',B)-v[:16,i]).max() for i,h in enumerate((32,96)))
 assert err<.0002,err
 for mode in jobs()[card::2]:
  target=R/(mode+'.npz')
  if target.exists():
   assert np.load(target)['sig']==sig;continue
  out=np.empty_like(v);check=0
  for i,h in enumerate((32,96)):
   for j in range(0,len(w),48):
    u=w[j:j+48,:64+h]
    out[j:j+48,i]=predict(net,u,mode,B)
    if j==0:
     z=u.copy();z[:,64:,-8:]+=np.arange(8)+10;z[:,64:,9:11]-=40
     check=max(check,abs(out[:len(z),i]-predict(net,z,mode,B)).max())
     assert check<1.e-7
   print(mode,h,check,flush=True)
  assert np.isfinite(out).all()
  atomic(target,pred=out,sig=sig,err=err,leak=check,t=t)
 print('COMPLETE',card)
if __name__=='__main__':main(int(sys.argv[1]))

from base16 import *
import torch
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
def gpu(v):return torch.as_tensor(v,device='cuda',dtype=torch.float64)
def median8(t):
 v=t.sort(dim=-1).values
 return (v[...,3:4]+v[...,4:5])*.5
def features(z):
 t=torch.linspace(-.5,.5,z.shape[-2],device='cuda',dtype=z.dtype).reshape(-1,1)
 d=z[:,-1]-z[:,0]
 u=z-z.mean(-2,keepdim=True);u=u-median8(u)
 b=(u*t).sum(-2)/(t*t).sum()
 r=u-u.mean(-2,keepdim=True)-b[:,None,:]*t
 return torch.stack([d-median8(d),b,r.square().mean(-2).sqrt()],1)
def process(k):
 lock16=guard(k);f=R/(k+'.npz');b=hourly(k)
 sig=hashlib.sha256(Path(__file__).read_bytes()+Path('reports/s16_codex/base16.py').read_bytes()+b[ev].tobytes()+jc.tobytes()+jt.tobytes()+ids.tobytes()).hexdigest()
 if f.exists():
  with np.load(f) as z:assert z['sig']==sig
  print('verified',k);return
 v=gpu(b);out={}
 # Include two preceding endpoints for the first confirmation in each run.
 j=I[(cal|te)&(age>=minimum-2)]
 assert (s[j]==s[j-587]).all()
 for h in [24,48]:
  lag=torch.arange(h,-1,-1,device='cuda')*12
  bg=torch.cat([features(v[torch.as_tensor(t,device='cuda')[:,None]-lag]) for t in np.array_split(j,32)])
  out[f'bg{h}']=bg.cpu().numpy()
  base=v[torch.as_tensor(ix,device='cuda')[:,:,None]-lag]
  for lab in shapes:
   inc=gpu(inject(lab,h))[None,:,:,None]*gpu(vec)[:,None,None,:]
   for amp in [2,4]:
    inp=base[:,None]+amp*inc
    out[f'{lab}{h}_{amp}']=features(inp.reshape(-1,h+1,8)).reshape(len(ids),18,3,3,8).cpu().numpy()
 assert all(np.isfinite(v).all() for v in out.values())
 dump(f,sig=sig,idx=j,**out)
 print('done',k,torch.cuda.max_memory_allocated()//2**20)
if __name__=='__main__':
 for k in sys.argv[1:]:process(k)

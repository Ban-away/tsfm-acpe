"""Additional experiment. Spatial contrasts against all other seven probes."""
from base16 import *
from gpu16 import gpu,features
import torch,itertools
def increments():
 pairs=np.array(list(itertools.combinations(range(8),2)))
 U=np.eye(8)
 modes=np.concatenate([vec,U[pairs[:,0]]+U[pairs[:,1]],-U[pairs[:,0]]-U[pairs[:,1]],U[pairs[:,0]]-U[pairs[:,1]],U[pairs[:,1]]-U[pairs[:,0]]])
 return modes
def pair_stats(z):
 t=torch.linspace(-.5,.5,25,device='cuda',dtype=z.dtype).reshape(1,-1,1)
 v=z-z.mean(1,keepdim=True);b=(v*t).sum(1)/t.square().sum()
 r=v-t*b[:,None,:]
 cov=r.transpose(1,2)@r/25
 u=cov.diagonal(dim1=1,dim2=2)
 rms=(u[:,:,None]+u[:,None,:]-2*cov).clamp(min=0).sqrt()
 return b[:,:,None]-b[:,None,:],rms
def process(k):
 lock16=guard('pair'+k)
 f=R/('pair'+k+'.npz');b=hourly(k)
 sig=hashlib.sha256(Path(__file__).read_bytes()+Path('reports/s16_codex/base16.py').read_bytes()+Path('reports/s16_codex/gpu16.py').read_bytes()+b[ev].tobytes()+jc.tobytes()+ids.tobytes()).hexdigest()
 if f.exists():
  with np.load(f) as z:assert z['sig']==sig
  print('verified',k);return
 v=gpu(b);lag=torch.arange(24,-1,-1,device='cuda')*12
 def track(j):return v[torch.as_tensor(j,device='cuda')[...,None]-lag]
 j=I[(cal|te)&(age>=minimum-2)]
 floor=gpu(np.median(torch.cat([pair_stats(track(t))[1] for t in np.array_split(jc,12)]).cpu().numpy(),0))
 mask=~torch.eye(8,device='cuda',dtype=torch.bool)
 assert (floor[mask]>0).all()
 with np.load(R/(k+'.npz')) as file:
  basefloor=gpu(np.median(file['bg24'][np.searchsorted(file['idx'],jc),2],0))
 def compute(z):
  p,r=pair_stats(z)
  score=p/torch.hypot(r,floor).clamp_min(1.e-10)
  med=score[:,mask].reshape(-1,8,7).sort(dim=-1).values[...,3]
  a=features(z);one=a[:,1]/torch.hypot(a[:,2],basefloor)
  return torch.stack([med,one],1)
 out={'bg':torch.cat([compute(track(t)) for t in np.array_split(j,32)]).cpu().numpy()}
 base=track(ix)
 for lab in shapes:
  modes=increments() if lab=='new' else vec
  delta=gpu(inject(lab,24))[None,:,:,None]*gpu(modes)[:,None,None,:]
  for amp in [2,4]:
   z=(base[:,None]+amp*delta).reshape(-1,25,8)
   out[lab+str(amp)]=torch.cat([compute(t) for t in z.split(4096)]).reshape(len(ids),len(modes),3,2,8).cpu().numpy()
 assert all(np.isfinite(v).all() for v in out.values())
 dump(f,sig=sig,idx=j,floor=floor.cpu().numpy(),**out)
 print('done',k)
if __name__=='__main__':process(sys.argv[1])

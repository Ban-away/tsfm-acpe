"""Additional continuous replay. Strictly separate terminal, first alarm and prior background."""
from base16 import *
from gpu16 import gpu,features,torch
def run(k):
 lock16=guard('path'+k);f=R/f'path_{k}.npz'
 b=hourly(k)
 sig=hashlib.sha256(b[ev].tobytes()+ids.tobytes()+Path(__file__).read_bytes()+Path('reports/s16_codex/base16.py').read_bytes()+Path('reports/s16_codex/gpu16.py').read_bytes()).hexdigest()
 if f.exists():
  with np.load(f) as z:assert z['sig']==sig
  print('verified',k);return
 v=gpu(b);lag=torch.arange(24,-1,-1,device='cuda')*12
 # 288 active endpoints; two preceding values for three-point confirmation.
 delta=np.arange(-289,1)
 rr=np.arange(-589,1)
 ramp=np.maximum(0,1+rr/288)
 trace=np.convolve(ramp,np.ones(12)/12,mode='valid')
 profile=trace[delta[:,None]-1-12*np.arange(24,-1,-1)]
 assert np.allclose(profile[-3:],inject('new',24))
 p=gpu(profile)
 out={}
 for amp in [2,4]:
  chunks=[]
  for t in np.array_split(ids,43):
   seq=torch.as_tensor(t[:,None]+delta,device='cuda')
   raw=v[seq[:,:,None]-lag]
   z=raw[:,None]+amp*p[:,:,None]*gpu(vec[2:])[:,None,None,:]
   chunks.append(features(z.reshape(-1,25,8))[:,1:].reshape(len(t),16,len(delta),2,8).cpu().numpy())
  out[f'v{amp}']=np.concatenate(chunks)
  with np.load(R/f'{k}.npz') as prev:assert np.max(abs(out[f'v{amp}'][:,:,-3:]-prev[f'new24_{amp}'][:,2:,:,1:]))<1e-8
 dump(f,sig=sig,**out)
 print('done',k)
if __name__=='__main__':run(sys.argv[1])

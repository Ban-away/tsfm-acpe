"""S15. New absolute response fits. Frozen features reused, no target history."""
from common9 import *
import torch
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
D=Path('reports/s15_codex'); R=Path('runs/s15_codex')
kind=sys.argv[1]
f=R/(kind+'.npz')
guard=(R/(kind+'.lock')).open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
idx=I[fit]
assert not (set(s[fit])&set(s[~fit]) or set(s[cal])&set(s[te]))
assert tm[fit].max()<tm[cal].min() and tm[cal].max()<tm[te].min()
u=x[q,1:]
v=y[q,:1]+y[q,3:]
assert np.isfinite(v).all() and np.isfinite(u).all()
cache=Path('runs/s9_codex/three')
enc=None
if kind in ('pre','rand1','rand2','rand3'):
 k={'pre':0,'rand1':1,'rand2':2,'rand3':3}[kind]
 sig=hashlib.sha256(Path('reports/s9_codex/three_encode.py').read_bytes()+q.tobytes()+x.tobytes()).hexdigest()
 assert (cache/f'encoder{k}.ok').read_text()==sig
 enc=np.load(cache/f'layers{k}.npy')[:,32:].astype(float)
digest=hashlib.sha256(Path(__file__).read_bytes()+q.tobytes()+x.tobytes()+v[fit].tobytes()+idx.tobytes()+ev.tobytes()+(enc.tobytes() if enc is not None else b'')).hexdigest()
if f.exists():
 a=np.load(f);assert a['digest']==digest and np.array_equal(a['idx'],ev)
 print('verified skip',kind);quit()
def gpu(a):return torch.as_tensor(a,device='cuda',dtype=torch.float64)
def std(a):
 z=a[fit];return gpu(((a-z.mean(0))/np.maximum(z.std(0),1e-8)).clip(-6,6))
if kind=='support':
 z=gpu((u-u[fit].mean(0))/[100.,2.,.5])
 base=z[idx]
 near=torch.cat([torch.cdist(z[j],base).amin(1) for j in np.array_split(ev,320)]).cpu().numpy()
 for i in np.linspace(0,len(ev)-1,16,dtype=int):
  assert abs(np.linalg.norm((u[fit]-u[ev[i]])/[100.,2.,.5],axis=1).min()-near[i])<1e-6
 dump(f,idx=ev,near=near,digest=digest)
else:
 # Regression on physical levels and changes plus normalized radial basis functions.
 a=std(np.hstack([u]+[u-x[q-h,1:] for h in [5,30,60]]))
 centers=idx[np.linspace(0,len(idx)-1,512,dtype=int)]
 def rbf(z):
  return torch.exp(-.5*torch.cdist(z,z[centers]).square()/z.shape[1])
 parts=[a,rbf(a[:,:3]),rbf(a)]
 if kind=='raw':
  enc=(x[q[:,None]+np.arange(-63,0),1:]-u[:,None,:]).reshape(n,-1)
 if enc is not None:
  h=std(enc);parts.extend([h/(h.shape[1]**.5),rbf(h)])
 else:assert kind=='physical'
 H=torch.cat(parts,dim=1);del parts
 mean=H[idx].mean(0);H-=mean
 F=H[idx]; V=gpu(v[fit]);m=V.mean(0)
 W=torch.linalg.solve(F.T@F+torch.eye(F.shape[1],device='cuda',dtype=F.dtype)*3,F.T@(V-m))
 pred=(H[ev]@W+m).cpu().numpy()
 assert pred.shape==(len(ev),8) and np.isfinite(pred).all()
 dump(f,idx=ev,pred=pred,digest=digest)
print('done',kind,torch.cuda.max_memory_allocated()//2**20)

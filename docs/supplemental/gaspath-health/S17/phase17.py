"""Five causal phases from one-minute means. Each confirmation stays on one phase."""
from base17 import *
from gpu16 import gpu,median8,torch
def offsets(lag):return -5*np.array([lag+2,lag+1,lag,2,1,0])
def curve17(t,label):
 if label.startswith('edge'):return (t>=-int(label[-1])).astype(float)
 if label=='pulse':return (t==0).astype(float)
 if label=='pulse5':return ((t>=0)&(t<5)).astype(float)
 if label.startswith('linear'):return np.clip((t+.5)/int(label[6:]),0,1)
 if label.startswith('thermal'):return 1-np.exp(-np.maximum(t+.5,0)/int(label[7:]))
 raise ValueError()
labels=['edge0','edge1','edge2','edge3','edge4','linear1','linear5','linear15','linear30','thermal5','thermal15','pulse','pulse5']
def loadlag(lag):
 lock=guard('phase'+str(lag));f=R/f'phase{lag}.npz'
 sig=hashlib.sha256(Path(__file__).read_bytes()+q.tobytes()+y[:,[0,*range(3,11)]].tobytes()+ids.tobytes()+jc.tobytes()+Path('reports/s16_codex/gpu16.py').read_bytes()).hexdigest()
 if f.exists():
  with np.load(f) as z:assert z['sig']==sig
  print('verified',lag);return
 v=gpu(y[:,:1]+y[:,3:]);off=offsets(lag)[None,:]-np.arange(5)[:,None]
 def stat(u):
  a=u[...,:3,:];b=u[...,3:,:];l=a.mean(-2);r=b.mean(-2)
  da=a-l[...,None,:];db=b-r[...,None,:]
  var=((da-median8(da)).square()+(db-median8(db)).square()).mean(-2)*.5
  return r-l-median8(r-l),var
 def hist(j):return v[torch.as_tensor(q[j][...,None,None]+off,device='cuda')]
 j=I[(cal|te)&(age>=300)]
 assert (q[j]-q[j-299]==1495).all()
 base=torch.cat([torch.stack(stat(hist(t)),1) for t in np.array_split(j,32)])
 assert torch.isfinite(base).all()
 # Each phase uses its own calibration scale before pooling.
 where=np.searchsorted(j,jc)
 floor=gpu(np.median(base[where,1].cpu().numpy(),0));assert floor.min()>0
 z=base[:,0]/torch.sqrt(base[:,1]+floor)
 mu=gpu(np.median(z[where].cpu().numpy(),0))
 scale=gpu(1.4826*np.median(abs((z[where]-mu).cpu().numpy()),0))
 assert scale.min()>0
 def confirm(w):
  # [...,time,phase,probe] -> same sign minimum over three endpoints
  t=w.unfold(-3,3,1)
  return t.amin(-1).clamp(min=0)+t.amax(-1).clamp(max=0)
 bg=torch.zeros((n,5,8),device='cuda',dtype=torch.float64);bg[j]=(z-mu)/scale
 out={'bg':confirm(bg)[jc-2].cpu().numpy(),'late':confirm(bg)[jt-2].cpu().numpy(),'floor':floor.cpu().numpy(),'mu':mu.cpu().numpy(),'scale':scale.cpu().numpy()}
 vp=ids[:,None]-144+np.arange(-2,12)
 out['original']=confirm(bg[vp]).cpu().numpy()
 raw=hist(vp)
 t=5*np.arange(-2,12)[:,None,None]+off
 for label in labels:
  unit=gpu(curve17(t,label))[...,None]*gpu(vec[2:])[:,None,None,None,:]
  for amp in [2,4]:
   parts=[]
   for sub in raw.split(32):
    d,r=stat(sub[:,None]+amp*unit)
    parts.append(confirm((d/torch.sqrt(r+floor)-mu)/scale))
   out[label+str(amp)]=torch.cat(parts).cpu().numpy()
 assert all(np.isfinite(v).all() for v in out.values())
 dump(f,sig=sig,**out)
 print('done',lag)
if __name__=='__main__':loadlag(int(sys.argv[1]))

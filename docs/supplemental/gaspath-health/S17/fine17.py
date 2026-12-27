from base17 import *
from gpu16 import gpu,median8,torch
from phase17 import curve17
patterns=['edge0','linear1','linear5','linear15','linear30','thermal5','thermal15','pulse','pulse5']
t=np.arange(-69,1)
def matrix(style):
 vecs=[]
 for h in ([0] if style=='abruptfine' else [0,10,20,35]):
  for lag in range(5,26):
   r=(t>=-lag).astype(float) if h==0 else np.clip((t+lag+h)/h,0,1)
   vecs.append(r-r.mean())
 return np.stack(vecs,1)
def windows():
 # Both the 24h common difference and 25-hourly-position trend need 300 points.
 js=I[te&(age>=301)&~np.isin(s,gs)]
 ext=np.concatenate([g[301:len(g)-11:144] for g in blocks(te) if len(g)>=313 and s[g[0]] not in gs])
 starts=np.r_[ids-144,ext]
 vp=starts[:,None]+np.arange(-2,12)
 assert (s[vp[:,0]-299]==s[vp[:,-1]]).all()
 assert not set(s[ext])&set(gs)
 return js,ext,vp
def train(style):
 lock=guard('profile_'+style)
 js,ext,vp=windows()
 f=R/('profile_'+style+'.npz')
 src=[Path(__file__),Path('reports/s16_codex/gpu16.py'),D/'phase17.py']
 sig=hashlib.sha256(b''.join(p.read_bytes() for p in src)+q.tobytes()+y.tobytes()+vp.tobytes()+jc.tobytes()).hexdigest()
 if f.exists():
  with np.load(f) as z:assert z['sig']==sig
  print('verified',style);return
 v=gpu(y[:,:1]+y[:,3:])
 mat=gpu(matrix(style));mag=mat.square().sum(0).sqrt();A=mat/mag
 def response(raw):
  u=raw-raw.mean(-2,keepdim=True);u=u-median8(u);u=u-u.mean(-2,keepdim=True)
  c=u.transpose(-2,-1)@A
  ii=c.abs().argmax(-1,keepdim=True)
  best=c.gather(-1,ii).squeeze(-1)
  b=best/mag[ii.squeeze(-1)]
  r2=((u.square().sum(-2)-best.square())/70).clamp(min=0.)
  return torch.stack([b,r2],-2)
 def hist(i):return v[torch.as_tensor(q[i][...,None]+t,device='cuda')]
 j=I[(cal|te)&(age>=299)]
 assert (q[j]-q[j-299]==299*5).all()
 base=torch.cat([response(hist(k)) for k in np.array_split(j,80)])
 assert torch.isfinite(base).all()
 out={'idx':j,'base':base.cpu().numpy(),'starts':vp[:,2]}
 inp=hist(vp)
 dt=np.arange(-2,12)[:,None]*5+t
 for label in patterns:
  shift=gpu(curve17(dt,label))[...,None]*gpu(vec[2:])[:,None,None,:]
  for amp in [2,4]:
   out[label+str(amp)]=torch.cat([response(x0[:,None]+amp*shift) for x0 in inp.split(16)]).cpu().numpy()
 if style=='transitionfine':
  j0=ids[:,None]+np.arange(-289,1)
  inp=hist(j0)
  ramp=np.maximum(0,1+(5*np.arange(-289,1)[:,None]+t)/1440)
  shift=gpu(ramp)[...,None]*gpu(vec[2:])[:,None,None,:]
  for amp in [2,4]:
   out['slow'+str(amp)]=torch.cat([response(x0[:,None]+amp*shift) for x0 in inp.split(2)]).cpu().numpy()
 assert all(np.isfinite(u).all() for u in out.values())
 dump(f,sig=sig,**out)
 print('done',style,len(j),len(ext),len(set(s[ext])))
if __name__=='__main__':train(sys.argv[1])

"""Separate signed lag values under a constant-level constraint, on frozen block 12."""
from base43 import *
from cache42 import run,net21,unpack,end42,points,torch
from relation42 import Bridge,nn
SDS=tuple(range(420,425))
TASK=(('dual','response','role','direct'),('post','boundary','uniform','native'))
def cuda(a):return torch.as_tensor(a,device='cuda',dtype=torch.float32)
def weight(n):
 return nn.Parameter(torch.randn(*n)*.14)
class Contrast(nn.Module):
 def __init__(self,mode):
  super().__init__();self.mode=mode
  self.query=nn.Linear(768,24)
  self.channel=weight((1,3,1,24));self.block=weight((1,1,3,24))
  self.key=weight((2,3,24));self.lag=weight((2,5,24))
  self.value=weight((2,5,3,24))
  self.proj=nn.Linear(24,16 if mode=='direct' else 768,bias=False)
  nn.init.zeros_(self.proj.weight)
 def message(self,z,v):
  # z [batch,target,forecast patch,768], v [batch,lag,6].
  b=len(z);s=z.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-9)
  q=self.query(z/s)
  if self.mode=='role':q=torch.zeros_like(q)
  q=torch.tanh(q+self.channel+self.block).reshape(b,9,24)
  v=v.reshape(b,5,2,3).transpose(1,2)
  if self.mode=='response':v=torch.stack([v[:,0],v[:,1]*0],1)
  if self.mode=='boundary':v=torch.stack([v[:,0]*0,v[:,1]],1)
  k=torch.tanh(torch.einsum('bfld,fdm->bflm',v.abs(),self.key)+self.lag)
  values=torch.einsum('bfld,fldm->bflm',v,self.value)
  att=torch.einsum('bim,bflm->bifl',q,k)/np.sqrt(24.)
  a=att.softmax(-1)
  if self.mode=='uniform':a=torch.ones_like(a)/5
  y=torch.einsum('bifl,bflm->bim',a,values).reshape(b,3,3,24)
  return self.proj(y),s,a
 def forward(self,net,z,base,loc,scale,v,attention=False):
  shift,rms,w=self.message(z,v)
  if self.mode=='direct':
   h=end42(net,base)
   pred=net.output_patch_embedding(h).reshape(*h.shape[:-1],net.num_quantiles,16)
   patch=pred[...,net.chronos_config.quantiles.index(.5),:]+shift
   o=net.instance_norm.inverse(patch.reshape(-1,48),(loc.reshape(-1,1),scale.reshape(-1,1))).reshape(-1,3,48)
  else:
   ff=net.encoder.block[-1].layer[2];dz=shift*rms
   hidden=(ff(base)+dz) if self.mode=='post' else ff(base+dz)
   o=points(net,net.encoder.final_layer_norm(hidden),loc,scale)
  y=unpack(o)
  return (y,w.reshape(len(z),3,3,2,5)) if attention else y
def frozen(seed):
 z=Bridge('self').cuda()
 z.load_state_dict(torch.load(OLD/f'rel_pre_self_{seed}.pt',map_location='cuda',weights_only=True))
 return z.eval().requires_grad_(False)
@torch.no_grad()
def initial(m,z):
 rms=z.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-9)
 q=torch.tanh(m.q(z/rms)+m.role+m.horizon)
 return z+m.mix(torch.cat([q,torch.zeros_like(q)],-1))*rms
def add_new():
 lock=guard('extra')
 if (R/'extra.npz').exists():return
 net=net21(0);d=data();q=d['p']==3
 with torch.no_grad():
  z,loc,scale,v=run(net,d['x'][q])
  out=unpack(v);err=(unpack(points(net,end42(net,z),loc,scale))-out).abs().max()
  assert err<.001
  a=dict(z=z,loc=loc,scale=scale,median=out)
  for seed in SDS:
   branch=frozen(seed)
   a[str(seed)]=branch(net,z,loc,scale)
   e=abs(unpack(points(net,end42(net,initial(branch,z)),loc,scale))-a[str(seed)]).max()
   assert e<.001
  save('extra',**{k:b.cpu().numpy() for k,b in a.items()})
 print('extra predictions cached',len(z))
def cached(seed=None):
 with np.load(R/'extra.npz') as e:
  if seed is None:return np.concatenate([np.load(OLD/'cache0.npz')['median'],e['median']])
  return np.concatenate([np.load(OLD/f'rel_pre_self_{seed}.npz')['y'],e[str(seed)]])
def train(card):
 assert torch.cuda.device_count()==1
 lock=guard(f'train{card}');net=net21(0);d=data()
 with np.load(OLD/'cache0.npz') as c,np.load(R/'extra.npz') as e:
  z,loc,scale=[cuda(np.concatenate([c[k],e[k]])) for k in ['z','loc','scale']]
 g=d['g'];fit=d['p']==0;ix=np.flatnonzero(fit);ca=np.flatnonzero(d['p']==1)
 w=cuda(1/np.bincount(g)[g]);Y=cuda(d['y']);s=cuda(np.median(d['x'][fit].std(1),0))
 assert len(z)==len(Y)==33932 and len(ix)==9085 and len(ca)==7536
 v=cuda(features(d,fit))
 def split(j):return np.array_split(j,(len(j)+191)//192)
 native=cuda(cached())
 config=hashlib.sha256(Path(__file__).read_bytes()+(D/'base43.py').read_bytes()).hexdigest()
 for seed in SDS:
  origin=frozen(seed);baseall=torch.cat([initial(origin,q) for q in z.split(384)])
  old=cuda(cached(seed))
  for mode in TASK[card]:
   key=f'{mode}_{seed}';path=R/(key+'.npz')
   if path.exists():
    assert np.load(path)['code'].item()==config;continue
   base=z if mode=='native' else baseall;zero=native if mode=='native' else old
   torch.manual_seed(1000+seed);rng=np.random.default_rng(1000+seed)
   model=Contrast(mode).cuda()
   opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.01)
   def predict(j,att=False):return model(net,z[j],base[j],loc[j],scale[j],v[j],att)
   def loss(y,j):return (((y-Y[j]).abs()/s).mean((1,2))*w[j]).sum()
   with torch.no_grad():
    initial_error=float(abs(predict(ix[:80])-zero[ix[:80]]).max())
    assert initial_error<.0001
   rows=[];best=np.inf
   for epoch in range(13):
    if epoch:
     order=rng.permutation(ix)
     for k in range(0,len(ix),192):
      j=order[k:k+192];opt.zero_grad(set_to_none=True)
      err=loss(predict(j),j)*len(ix)/(28*len(j))
      err.backward();nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
    if epoch in (0,1,2,4,8,12):
     with torch.no_grad():score=float(sum(loss(predict(j),j) for j in split(ca))/17)
     rows.append([epoch,score,0])
     if score<best:
      ep=epoch;best=score;params={k:a.detach().clone() for k,a in model.state_dict().items()}
   model.load_state_dict(params);rows[np.argmin(np.array(rows)[:,1])][2]=1
   with torch.no_grad():
    outputs,weights=zip(*(predict(j,True) for j in split(np.arange(len(g)))))
    y=torch.cat(outputs);a=torch.cat(weights)
    assert torch.isfinite(y).all() and abs(float(loss(y[ca],ca)/17)-best)<.00002
    assert float(abs(a.sum(-1)-1).max())<1.e-5
    # Zero contrast check for the selected nonzero model, independent of training.
    j=ca[:64];z0=model(net,z[j],base[j],loc[j],scale[j],v[j]*0)
    err0=float(abs(z0-zero[j]).max());assert err0<.0001
    A=mean(a.cpu().numpy()[fit],g[fit]).mean(0)
   f=R/(key+'.pt');tmp=R/(key+'.tmp');torch.save(params,tmp);tmp.replace(f)
   save(key,code=config,y=y.cpu().numpy(),train=np.array(rows),attention=A,init=initial_error,zero=err0,params=sum(a.numel() for a in model.parameters()))
   print(key,ep,round(best,7),flush=True)
 print('done',card,flush=True)
if __name__=='__main__':
 if sys.argv[1]=='extra':add_new()
 else:train(int(sys.argv[1]))

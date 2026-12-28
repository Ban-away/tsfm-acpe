"""Shared state memory branch for the spatial mean only. All other outputs stay frozen."""
from features29 import *
from model28 import torch,model
from torch import nn
import time
def ten(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
modes=('query','uniform','instant','external','plain','standalone','dense')
class Thermal(nn.Module):
 def __init__(self,mode,xd,kd):
  super().__init__();self.mode=mode;self.hidden=mode in ('query','uniform','instant','external')
  self.branch=mode in ('query','uniform','instant')
  self.ctx=nn.Linear(xd+2,16)
  if self.hidden:self.latent=nn.Linear(768,16,bias=False)
  if mode=='dense':
   self.read=nn.Sequential(nn.Linear(xd+2+4*kd,128),nn.SiLU(),nn.Linear(128,96),nn.SiLU(),nn.Linear(96,2))
   return
  self.keys=nn.Linear(kd+4,16,bias=False)
  self.values=nn.Sequential(nn.Linear(kd+4,24),nn.SiLU(),nn.Linear(24,16))
  self.mix=nn.Sequential(nn.Linear(32,32),nn.SiLU(),nn.Linear(32,12),nn.Tanh())
  if self.branch:
   self.update=nn.Linear(12,768,bias=False)
   self.reduce=nn.Linear(768,12,bias=False)
  self.read=nn.Linear(12,2)
 def forward(self,h,x,k,l,v,tower):
  ff,ln=tower
  base=l if self.mode in ('standalone','dense') else v
  ctx=torch.cat([x,(l/2).asinh()[:,None],((base-l)/.5).asinh()[:,None]],1)
  a=torch.full((len(l),4),.25,device=h.device)
  if self.mode=='dense':o=self.read(torch.cat([ctx,k.flatten(1)],1))
  else:
   q=self.ctx(ctx)
   if self.hidden:
    norm=ff.layer_norm(h)
    q=q+.2*self.latent(norm/norm.square().mean(1,keepdim=True).clamp(min=1e-10).sqrt())
   q=q.tanh()
   if self.mode=='instant':k=k[:,0:1].expand_as(k)
   token=torch.cat([k,torch.eye(4,device=h.device)[None].expand(len(k),-1,-1)],2)
   if self.mode!='uniform':
    a=(self.keys(token)*q[:,None]).sum(2).div(4.).softmax(1)
   z=(a[:,:,None]*self.values(token)).sum(1)
   c=self.mix(torch.cat([q,z],1))
   if self.branch:
    # Copy the mean token only. The original prediction and contrasts never see this update.
    dh=h.square().mean(1,keepdim=True).clamp(min=1e-10).sqrt()*self.update(c)
    z0=ln(ff(h))
    change=(ln(ff(h+dh))-z0)/z0.square().mean(1,keepdim=True).clamp(min=1e-10).sqrt()
    c=c+self.reduce(change)
   o=self.read(c)
  mu=base+o[:,0];s=.035+torch.exp(-1.+3.*(o[:,1]/3.).tanh())
  return mu,s,a
def label(card):return ('P','M')[card]
def read_inputs(card):
 w,g,f,t=dataset()
 X,K,L,err,tail=inputs(card,w,g,f)
 H,V=cached(card,t)
 Y=block(center(w[:,:,9:10]))[:,:,0]
 assert np.allclose(Y[f<3],np.load('runs/s24_codex/actual96.npz')['y'][:,[1,5],2])
 return g,f,t,X,K,L,H,V,Y,err,tail
def split(x):return ten(x).flatten(0,1)
def make_batches(g,f,seed):
 idx=np.flatnonzero(f==0);wt=counts(g[idx]);rng=np.random.default_rng(seed)
 for _ in range(650):
  i=rng.choice(idx,size=160,p=wt)
  yield torch.as_tensor(i*2+rng.integers(0,2,len(i)),device='cuda')
def signature_fit(card):
 name=['commonP','commonNP'][card]
 return signature(__file__,D/'features29.py',D/'hidden29.py',D/'common29.py',D/'protocol.md',R/(name+'_32.npz'),R/(name+'_96.npz'))
def run(card):
 guard0=guard('fit'+str(card));start=time.time()
 net=model();tower=nn.Sequential(net.encoder.block[-1].layer[2],net.encoder.final_layer_norm)
 tower.requires_grad_(False).eval();sig=signature_fit(card)
 g,f,t,X,K,L,H,V,Y,err,tail=read_inputs(card)
 s0=plain_scale(X,K,Y-V[:,:,0],g,f==0)
 atomic(R/f'base{card}.npz',t=t,ref=V[:,:,0],y=Y,linear=L,scale=s0,sig=sig,err=err,tail=tail)
 print('inputs checked',label(card),len(g),err,tail,flush=True)
 x,k,l,h,v,y=map(split,(X,K,L,H,V[:,:,0],Y))
 allix=torch.arange(len(y),device='cuda')
 rows=[]
 for mode in modes:
  for seed in seeds:
   name=f'{mode}{card}_{seed}';path=R/(name+'.npz');pt=R/(name+'.pt')
   if path.exists():
    a=np.load(path);assert a['sig']==sig and pt.exists()
    rows.append([mode,seed,*a['row']]);continue
   torch.manual_seed(seed)
   m=Thermal(mode,X.shape[-1],K.shape[-1]).cuda()
   npar=sum(p.numel() for p in m.parameters())
   opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01)
   for step,i in enumerate(make_batches(g,f,seed)):
    mu,s,_=m(h[i],x[i],k[i],l[i],v[i],tower)
    loss=(s.log()+abs(y[i]-mu)/s).mean()
    opt.zero_grad(set_to_none=True);loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
    opt.step()
   m.eval()
   with torch.no_grad():
    parts=[m(h[i],x[i],k[i],l[i],v[i],tower) for i in allix.split(768)]
    mu,s,a=[torch.cat(items).cpu().numpy() for items in zip(*parts)]
    assert np.isfinite(mu).all() and np.isfinite(s).all() and s.min()>0 and np.allclose(a.sum(1),1)
    tmp=pt.with_suffix('.tmp');torch.save({'signature':sig,'weights':m.state_dict()},tmp);tmp.replace(pt)
    row=[npar,650,err,tail,float(loss.detach())]
    atomic(path,mu=mu.reshape(-1,2),scale=s.reshape(-1,2),alpha=a.reshape(-1,2,4),sig=sig,row=row)
    rows.append([mode,seed,*row]);print(name,npar,row[-1],round(time.time()-start),flush=True)
 write('train'+str(card),rows,'method seed parameters steps observation_leak later_leak last_loss')
 print('COMPLETE fit',card)
if __name__=='__main__':run(int(sys.argv[1]))

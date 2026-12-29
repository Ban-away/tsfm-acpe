"""A block-conditioned state evolves at one-second steps, lifted before or after FFN."""
from common44 import *
from encode21 import torch,nn,net21
import time
TASKS=[['template'],['random_template']]
SEEDS=[440,441,442,443,444]
def basis(method):return method if method in ['shared','instant','reset'] else 'specific'
def rms(x):return x.square().mean(-1,keepdim=True).clamp_min(1.e-14).sqrt()
def tensor(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
class Bridge(nn.Module):
 def __init__(self):
  super().__init__()
  self.query=nn.Linear(768,24,bias=False)
  self.hist=nn.Linear(23,24)
  self.code=nn.Parameter(.08*torch.randn(6,3,24))
  self.rate=nn.Linear(24,12,bias=False)
  self.origin=nn.Linear(24,1)
  self.up=nn.Linear(13,768,bias=False)
  self.read=nn.Linear(768,1,bias=False)
  nn.init.zeros_(self.origin.weight);nn.init.zeros_(self.origin.bias)
  nn.init.zeros_(self.read.weight)
 def forward(self,h,c,m,coef,ff,method,inspect=False):
  if method=='bare':h=torch.zeros_like(h)
  s=rms(h) if method!='bare' else torch.ones_like(h[...,:1])
  q=torch.tanh(self.query(h/s)+self.hist(c)[:,None,None]+self.code)
  # First state has unit driving gain. Other gains depend on the hidden representation.
  drive=torch.cat([torch.ones_like(q[...,:1]),self.rate(q)],-1)
  # m integrates the 16 individual powers and the preceding end state exactly.
  state=torch.einsum('nbjk,nkjd->nbjd',m,drive)
  v=.15*self.up(state)*s
  if method.endswith('template'):
   at=self.mean_hidden*s
   delta=ff(at+v)-ff(at)
  elif method in ['outside','random_out','bare']:delta=v
  else:delta=ff(h+v)-ff(h)
  pred=coef*state[...,0]+self.origin(q).squeeze(-1)+self.read(delta/s).squeeze(-1)
  if inspect:return pred,v,q,state
  return pred
def run(card):
 guard=lock('attribute'+str(card));start=time.time()
 d=data();p=d['p'];g=d['g'];B=dict(np.load(R/'basis.npz'))
 y=tensor(B['Y']/B['scale']);C=tensor(B['context'])
 W=tensor(weights(g[p==0])*(p==0).sum());wc=tensor(weights(g[p==1]))
 tr=np.flatnonzero(p==0);ca=np.flatnonzero(p==1)
 assert np.array_equal(tr,np.arange(len(tr))) and np.array_equal(ca,len(tr)+np.arange(len(ca)))
 idx=tensor(d['inv']).long()
 epochs=[0,1,2,4,8,12];netid=-1
 for method in TASKS[card]:
  bid=int(method.startswith('random'))
  if netid!=bid:
   if netid>=0:del H,net,ff
   net=net21(bid);ff=net.encoder.block[-1].layer[2];netid=bid
   H=tensor(np.load(R/f'pre{bid}.npy',mmap_mode='c'))
  key=basis(method);m=tensor(B[key]);k=tensor(B['k_'+key])
  assert not ff.training and not any(par.requires_grad for par in ff.parameters())
  M=torch.zeros(6,3,768,device='cuda')
  for j in torch.arange(len(tr),device='cuda').split(512):
   z=H[idx[j]];M+=((z/rms(z))*W[j,None,None,None]).sum(0)/len(tr)
  mu=M/rms(M)
  for seed in SEEDS:
   name=method+'_'+str(seed)
   sign=sig(__file__,D/'review.md',D/'state44.py',D/'test.md',D/'choice.csv',D/'cache44.py',R/'basis.npz')
   if (R/(name+'.npz')).exists():
    assert str(np.load(R/(name+'.npz'))['sig'])==sign and (R/(name+'.pt')).exists()
    continue
   torch.manual_seed(seed)
   model=Bridge().cuda();model.register_buffer('mean_hidden',mu)
   opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
   def pred(j):return model(H[idx[j]],C[j],m[j],k,ff,method)
   best=np.inf;curve=[]
   for ep in range(13):
    if ep:
     for j in torch.randperm(len(tr),device='cuda').split(256):
      opt.zero_grad(set_to_none=True)
      loss=((pred(j)-y[j]).square()+.01).sqrt().mean(-1)
      loss=(W[j]*(loss[:,:5].mean(1)+loss[:,5])*.5).mean()
      loss.backward()
      torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
      opt.step()
    if ep in epochs:
     with torch.no_grad():
      out=torch.cat([pred(j)[:,-1] for j in torch.as_tensor(ca,device='cuda').split(512)])
      err=wc@(out-y[ca,-1]).abs()
      score=err.mean().item();curve.append([ep,score,*err.tolist()])
      if score<best:
       best=score;epoch=ep
       state={n:p.detach().cpu().clone() for n,p in model.state_dict().items()}
   assert np.isfinite(curve).all()
   model.load_state_dict(state)
   with torch.no_grad():
    out=torch.cat([pred(j) for j in torch.arange(len(p),device='cuda').split(512)]).cpu().numpy()*B['scale']
   assert np.isfinite(out).all()
   torch.save(state,R/(name+'.pt'))
   save(name,pred=out,epoch=epoch,curve=curve,sig=sign)
   print(name,epoch,best,round(time.time()-start,1),round(torch.cuda.max_memory_allocated()/1e9,1),flush=True)
 print('done',card)
if __name__=='__main__':run(int(sys.argv[1]))

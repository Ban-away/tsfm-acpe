"""Final-block extension. Temperatures cannot enter conditioning maps or their normalization."""
from base30 import *
from encode21 import torch,nn,F,net21,encode
from torch.utils.checkpoint import checkpoint
def ten(x):return torch.as_tensor(x,device='cuda')
def signature(rd):
 return sig(D/'principle.md',D/'protocol.md',D/'base30.py',D/'block30.py',D/'fit30.py',S/'base.npz',S/f'enc{rd}.npz',Path('models/chronos-2/config.json'))
class Context:
 def __init__(self,d,rd):
  self.net=net21(rd)
  self.tail=nn.Sequential(self.net.encoder.block[-1].layer[2],self.net.encoder.final_layer_norm)
  self.tail.requires_grad_(False).eval()
  x,dx=field(d);j,prev,ref,gid=index(d);self.gid=ten(gid);self.ref=ten(ref)
  self.x=ten(x.astype('f'));self.dx=ten(dx.astype('f'));self.lag=ten(np.arange(-48,0))
  self.e=ten(d['err'].astype('f'));self.tag=signature(rd)
  with np.load(S/f'enc{rd}.npz') as u:
   self.s=ten(u['s']);self.q=ten(u['q']);self.b=ten(u['b']);self.scale=float(u['scale'])
   assert u['err']<2.e-5
  idx=np.linspace(0,len(self.x)-1,96).astype(int);self.verify(idx,d)
 def verify(self,j,d):
  a=d['h'][j];s,_,b=encode(self.net,a-a[:,-1:])
  z=encode(self.net,a-a[:,-1:],True)
  self.diff=[abs(s-self.s[j]).max().item(),abs(b-self.b[j]).max().item(),abs(z-self.b[j]).max().item()]
  assert max(self.diff)<.00015,self.diff
def suffix(w):
 v=w.flip(1).cumsum(1).flip(1)
 return F.pad(v,(0,1))
def bound(w,style):
 h=suffix(w)
 scale=h.abs().amax(1) if style=='oldbound' else h.amax(1)-h.amin(1)
 return w*(.2/scale.clamp(min=.2))[:,None]
def project(k,t):
 return k-k.mean(1,keepdim=True)-t*((k*t).sum(1,keepdim=True))
def solve(G,q):
 # SPD, ridge .10, four tanh features. An inverse iteration avoids a device synchronization.
 m=torch.eye(4,device=q.device).expand_as(G)
 b=m/G.diagonal(dim1=1,dim2=2).sum(1)[:,None,None]
 for _ in range(10):b=b@(2*m-G@b)
 return (b@q[:,:,None]).squeeze(2)
class SplitBlock(nn.Module):
 def __init__(self,mode):
  super().__init__();self.mode=mode
  self.tiny=mode=='tiny'
  self.dim=15 if mode=='noheat' else 27
  self.raw=mode=='free';self.internal=mode not in ('tiny','external')
  self.key=nn.Linear(self.dim+(0 if self.tiny else 96),4,bias=False)
  self.down=nn.Linear(self.dim+8,12,bias=False)
  self.up=nn.Linear(12,768,bias=False)
  self.local=nn.Sequential(nn.Linear(self.dim+8,24),nn.SiLU(),nn.Linear(24,2))
  self.read=nn.Linear(768,2,bias=False)
  nn.init.normal_(self.read.weight,std=.00045)
  nn.init.normal_(self.local[-1].weight,std=.01)
  nn.init.zeros_(self.local[-1].bias)
  self.register_buffer('tau',F.normalize(torch.arange(48,dtype=torch.float32)-23.5,dim=0)[None,:,None])
 def condition(self,c):
  x=c.x[:,:self.dim]
  if not self.tiny:x=torch.cat([x,.25*c.q],1)
  return self.key(x).tanh()
 def forward(self,c,j,style='main',prepared=None,hidden=None):
  i=j[:,None]+c.lag
  if prepared is None:
   a=c.ref[c.gid[j]]
   seq=self.condition_chunk(c,torch.cat([j[:,None],i,a],1))
   k=seq[:,1:49];delta=seq[:,0]-seq[:,49:].mean(1)
  else:
   v,mean=prepared;k=v[i];delta=v[j]-mean[c.gid[j]]
  d=k if self.raw else project(k,self.tau)
  G=d.transpose(1,2)@d/48+.1*torch.eye(4,device=j.device)
  a=solve(G,delta)
  ctx=torch.cat([c.dx[j,:self.dim],delta,a*.1],1)
  out=self.local(ctx)
  if not self.tiny:
   if self.internal and style!='nobridge':
    z=c.s[j] if hidden is None else hidden
    state=c.tail(z+.10*c.scale*self.up(self.down(ctx).tanh()))
   else:state=c.b[j]
   out=out+self.read(state)
  response=out[:,0]
  gain=torch.sigmoid(out[:,1])
  w=(d@a[:,:,None]).squeeze(2)*gain[:,None]/48
  if not self.raw:w=bound(w,style)
  if self.mode=='static' or style=='noadapt':w=w*0
  correction=(w*c.e[i]).sum(1)
  return response,correction,w,gain,(G@a[:,:,None]).squeeze(2)-delta
 def condition_chunk(self,c,idx):
  x=c.x[idx,:self.dim]
  if not self.tiny:x=torch.cat([x,.25*c.q[idx]],2)
  return self.key(x).tanh()
 @staticmethod
 def step(error,earlier,state,beta=.25):
  # error includes the observed temperature; earlier is computed without this observation.
  r=error-earlier
  innovation=r-state
  return r,innovation,state+beta*innovation
 @torch.no_grad()
 def rollout(self,c,j,bias,w):
  # Separate recurrent coordinate, never used for the protected reference or gain.
  restart=torch.cat([torch.ones_like(j[:1],dtype=torch.bool),c.gid[j[1:]]!=c.gid[j[:-1]]])
  means=bias+(w*c.e[j[:,None]+c.lag]).sum(1)
  z=(c.e[j]-means).cpu().numpy();reset=restart.cpu().numpy()
  prior=np.zeros_like(z)
  for t in range(1,len(z)):
   if not reset[t]:prior[t]=.75*prior[t-1]+.25*z[t-1]
  return self.step(c.e[j],means,ten(prior))[:2]

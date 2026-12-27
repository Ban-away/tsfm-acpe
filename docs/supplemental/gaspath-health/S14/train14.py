from cache14 import *
import torch.nn as nn
import torch.nn.functional as F
def gpu(a):return torch.as_tensor(a,device='cuda',dtype=torch.float32)
class Adapter(nn.Module):
 def __init__(self,parent):
  super().__init__()
  self.orig=parent
  self.left=nn.Linear(parent.in_features,4,bias=False,device='cuda')
  self.right=nn.Linear(4,parent.out_features,bias=False,device='cuda')
  nn.init.zeros_(self.right.weight)
 def forward(self,x):return self.orig(x)+self.right(self.left(x))
class Block(nn.Module):
 def __init__(self,d):
  super().__init__();self.d=d
  self.conv=nn.Conv1d(64,64,3,dilation=d)
  self.norm=nn.LayerNorm(64)
 def forward(self,u):
  return u+F.gelu(self.norm(self.conv(F.pad(u.transpose(1,2),(2*self.d,0))).transpose(1,2)))
class Net(nn.Module):
 def __init__(self,kind):
  super().__init__();self.kind=kind
  self.entry=nn.Linear(12*16+1,64)
  self.core=nn.GRU(64,64,2,batch_first=True) if kind=='gru' else nn.Sequential(*[Block(d) for d in [1,2,4,8]])
  self.head=nn.Linear(64,9)
 def forward(self,x):
  u=self.core(self.entry(x))
  if self.kind=='gru':u=u[0]
  z=self.head(u[:,8:])
  return z[:,:,:1]+.35*(z[:,:,1:]-z[:,:,1:].mean(-1,keepdim=True))
def train(worker):
 guard=lock('train'+str(worker))
 w,y,c,l,f,s,g=load()
 # Reserve last eight original fit runs for checkpoint selection; never train on calibration.
 ids=pd.unique(g[f==0]);val=np.isin(g,ids[-8:]);fit=(f==0)&~val
 xs=prepare(w);N=len(w)
 normalizer=np.array([100,30,10,1]+[.35]*8)
 z=np.nan_to_num(xs/normalizer,nan=0.).reshape(N,16,192)
 z=gpu(np.concatenate([z,np.broadcast_to((np.arange(16)>=8)[None,:,None],(N,16,1))],2))
 target=gpu(y);wt=gpu(weights(g[fit])*fit.sum())
 ix=np.where(fit)[0]
 if worker==0:
  m=model()
  stack=[np.load(R/f'end{j}.npz') for j in range(1,9)]
  aa,mu,sd=[gpu(np.stack([v[k] for v in stack],1)) for k in ['a','mu','sd']]
  att=m.encoder.block[-1].layer[1].self_attention
  q,v=att.q,att.v
 for kind in (['lora'] if worker==0 else ['gru','tcn']):
  for seed in [42,123,789]:
   name=kind+str(seed);dest=R/(name+'.npz')
   sig=hashlib.sha256(Path(__file__).read_bytes()+xs.tobytes()+y.tobytes()).hexdigest()
   if dest.exists():
    assert np.load(dest)['sig'].item()==sig;continue
   torch.manual_seed(seed);rng=np.random.default_rng(seed)
   if kind=='lora':
    att.q=Adapter(q);att.v=Adapter(v)
    net=att
    def predict(i):
     return finish(m,aa[i].reshape(-1,12,768),mu[i].reshape(-1,12,1),sd[i].reshape(-1,12,1)).reshape(-1,8,8)
   else:
    net=Net(kind).cuda()
    def predict(i):return net(z[i])
   params={k:h for k,h in net.named_parameters() if h.requires_grad}
   opt=torch.optim.AdamW(params.values(),lr=.0005 if kind=='lora' else .001,weight_decay=.01)
   best=np.inf;log=[];saved=None
   for epoch in range(1,41):
    for j in np.array_split(rng.permutation(len(ix)),8):
     e=predict(ix[j])-target[ix[j]]
     b=e.mean(2)
     err=b.abs().mean(1)+2*(e-b[:,:,None]).abs().mean((1,2))
     loss=(err*wt[j]).mean()
     opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True);opt.step()
    with torch.no_grad():
     pred=predict(np.flatnonzero(val)).cpu().numpy()
    c0,l0=split(pred-y[val])
    score=avg(abs(c0).mean((1,2))+2*abs(l0).mean((1,2)),g[val])
    log.append(score)
    if score<best:
     best=score;time=epoch;saved={k:t.detach().clone() for k,t in params.items()}
    if epoch-time>=9:break
   with torch.no_grad():
    for k,h in params.items():h.copy_(saved[k])
    ans=np.concatenate([predict(i).cpu().numpy() for i in np.array_split(np.arange(N),32)])
   assert np.isfinite(ans).all()
   num=sum(t.numel() for t in params.values())
   torch.save({k:t.cpu() for k,t in saved.items()},R/(name+'.pt'))
   atomic(dest,out=ans,epoch=time,curve=log,npar=num,sig=sig)
   print(name,time,num,best)
if __name__=='__main__':train(int(sys.argv[1]))

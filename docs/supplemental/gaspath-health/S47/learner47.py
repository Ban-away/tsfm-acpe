"""Train two independent branches on identical S46 histories. Cross-fit by complete operating segments."""
from common47 import *
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import torch,time
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark=False
class TCN(nn.Module):
 def __init__(self,n):
  super().__init__()
  self.start=nn.Conv1d(3,32,1)
  self.layers=nn.ModuleList([nn.Conv1d(32,32,3,dilation=2**i) for i in range(8 if n==320 else 6)])
  self.out=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,90))
 def forward(self,x):
  v=self.start(x.transpose(1,2))
  for layer in self.layers:
   u=layer(F.pad(v,(2*layer.dilation[0],0)))
   v=v+.5*F.gelu(u)
  return self.out(v[:,:,-1])
class GRU(nn.Module):
 def __init__(self,n):
  super().__init__()
  self.rnn=nn.GRU(3,48,batch_first=True)
  self.out=nn.Linear(48,90)
 def forward(self,x):
  return self.out(self.rnn(x.contiguous())[1][-1])
class Two(nn.Module):
 def __init__(self,kind):
  super().__init__()
  self.branches=nn.ModuleList([kind(320),kind(64)])
 def forward(self,x):
  y=[]
  for a,net in zip((x,x.reshape(-1,64,5,3).mean(2)),self.branches):
   mu=a.mean(1,keepdim=True);sd=(a.var(1,correction=0,keepdim=True)+1.e-5).sqrt()
   z=net(torch.asinh((a-mu)/sd))
   y.append(mu+sd*z.reshape(-1,30,3))
  return torch.stack(y)
def T(x):return torch.as_tensor(x,dtype=torch.float32,device='cuda')
@torch.inference_mode()
def predict(net,x):
 net.eval()
 return np.concatenate([net(T(x[i:i+256])).cpu().numpy() for i in range(0,len(x),256)],axis=1)
def loss(net,x,y,sc):
 u=(net(x)-y[None])/sc
 return (u.square()+.05**2).sqrt().mean(dim=(0,2,3))
def learn(kind,seed,fold,x,y,g):
 torch.manual_seed(seed)
 net=Two(kind).cuda()
 opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
 obs,target=T(x),T(y)
 sc=T(amp);w=weights(g)
 @torch.no_grad()
 def evaluate():
  net.eval()
  return w@torch.cat([loss(net,obs[i:i+256],target[i:i+256],sc) for i in range(0,len(obs),256)]).cpu().numpy()
 initial=evaluate()
 rng=np.random.default_rng(seed*10+fold)
 net.train()
 for epoch in range(20):
  ix=torch.as_tensor(rng.choice(len(obs),size=len(obs),replace=True,p=w),device='cuda')
  for idx in ix.split(256):
   val=loss(net,obs[idx],target[idx],sc).mean()
   opt.zero_grad(set_to_none=True);val.backward()
   torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
   opt.step()
 final=evaluate()
 assert np.isfinite(final)
 return net,float(initial),float(final)
def main(card):
 assert_ready();key=['tcn','gru'][card];kind=[TCN,GRU][card];lk=lock(key)
 d=sample('original');o=sample('other')
 p=d['p'];g=d['g'];f=d['folds'];train=p==0
 hist=d['x'][:,:320,1:]-d['driver'][:,:320]
 alt=o['x'][:,:320,1:]-o['driver'][:,:320]
 truth=(d['x'][:,320:,1:]-d['driver'][:,320:]).reshape(len(g),30,16,3).mean(2)
 tic=time.monotonic()
 for seed in seeds:
  key0=key+str(seed)
  if (R/(key0+'.npz')).exists():
   assert (D/(key0+'.csv')).exists()
   continue
  vals=np.full((2,len(p),30,3),np.nan,dtype='f')
  seen=np.zeros(len(p),int);rec=[]
  for k in range(5):
   label=key0+'_fold'+str(k);dp=R/(label+'.pt')
   if k<4:
    fc=np.load(R/f'fold{k}.npz');t=fc['train'];j=fc['test'];x=fc['history'];y=fc['target']
    assert np.array_equal(t,np.flatnonzero(train&(f!=k)))
   else:
    t=np.flatnonzero(train);j=np.flatnonzero(~train);x=hist[t];y=truth[t]
   assert not set(g[t])&set(g[j]) and (f[j]==k).all()
   if dp.exists():
    obj=torch.load(dp,map_location='cpu',weights_only=True)
    assert obj['source']==sig(__file__,D/'protocol.md')
    net=Two(kind).cuda();net.load_state_dict(obj['state']);initial,final=obj['loss']
   else:
    net,initial,final=learn(kind,seed,k,x,y,g[t])
    obj={'state':net.state_dict(),'source':sig(__file__,D/'protocol.md'),'loss':[initial,final]}
    tmp=dp.with_suffix('.tmp');torch.save(obj,tmp);tmp.replace(dp)
   vals[:,j]=predict(net,hist[j]);seen[j]+=1
   if k==4:other=predict(net,alt)
   rec.append([key,seed,k,len(t),len(j),len(set(g[t])),len(set(g[j])),sum(a.numel() for a in net.parameters()),initial,final])
   print(key,seed,k,len(t),round(initial,6),round(final,6),round(time.monotonic()-tic),flush=True)
  assert np.isfinite(vals).all() and np.isfinite(other).all() and np.all(seen==1)
  save(key0,original=vals,other=other)
  write(key0,rec,'model seed fold train_windows predict_windows train_groups predict_groups parameters loss0 loss20')
 print('done',key,flush=True)
if __name__=='__main__':main(int(sys.argv[1]))

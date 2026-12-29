from base35 import *
import torch
from torch import nn
from original_a4 import PhysicsCrossAttentionHead
torch.set_num_threads(1)
class Network(nn.Module):
 def __init__(self,k):
  super().__init__()
  self.k=k
  if k in ['a4','random','bare']:
   self.net=PhysicsCrossAttentionHead(n_resp=3,n_cond=4,n_patches=26,subpatch_dim=64,cdyn_dim=56,use_zero_gate=False,use_tsfm=k!='bare')
  else:
   if k=='gru':self.net=nn.GRU(64,96,2,dropout=.05,batch_first=True)
   else:
    self.net=nn.ModuleList([nn.Sequential(nn.ConstantPad1d((2*dil,0),0),nn.Conv1d(64,64,3,dilation=dil),nn.SiLU(),nn.Dropout(.05)) for dil in [1,2,4,8]])
   self.out=nn.Sequential(nn.Linear((96 if k=='gru' else 64)+56,64),nn.SiLU(),nn.Linear(64,3))
   self.direct=nn.Linear(56,3,bias=False);nn.init.zeros_(self.direct.weight)
 def forward(self,x,c,t):
  if self.k in ['a4','random','bare']:return self.net(x,c,t)[0]
  if self.k=='gru':v=self.net(x)[0][:,-1]
  else:
   v=x.transpose(1,2)
   for op in self.net:v=v+op(v)
   v=v[:,:,-1]
  return self.out(torch.cat([v,c],1))+self.direct(c)
def run(card):
 h=lock('learn'+str(card));d=data();tr=d['p']==0
 w=weights(d['g'][tr]);x=d['x'];y=d['y'];c=summarize(x)
 assert c.shape[1]==56 and (x[:,320:,1:]==0).all()
 def sd(z):return np.sqrt(w@np.mean(z[tr].astype(float)**2,axis=1)).clip(1e-5)
 f=np.load(R/'base.npz')['fir']
 t=lambda v:torch.as_tensor(v,dtype=torch.float32,device='cuda')
 X=t(x/sd(x)).reshape(-1,26,16,4).transpose(2,3).reshape(-1,26,64)
 C=t(c/np.sqrt(w@(c[tr].astype(float)**2)).clip(1e-5))
 W=t(w*len(w))
 scale=np.median(abs(y[tr]),0)
 seeds=[42,123,789]
 assert (np.flatnonzero(tr)==np.arange(len(w))).all()
 key=sig(__file__,D/'original_a4.py',D/'common35.py',D/'base35.py',D/'training.md',R/'bench.npz',R/'base.npz')
 rows=[];tasks=(['a4','bare'] if not card else ['random','gru','tcn'])
 for mode in tasks:
  hidden=None;src=key
  if mode in ('a4','random'):
   path=R/('pca%d.npz'%card)
   hidden=t(np.load(path)['z']);src+=sig(path)
  for variant in ['raw','res']:
   anchor=f if variant=='res' else np.zeros_like(f)
   Y=t((y-anchor)/scale)
   for seed in seeds:
    tag=mode+'_'+variant+'_'+str(seed);file=R/(tag+'.npz')
    if file.exists():
     with np.load(file) as old:
      assert str(old['key'])==src+tag
      rows.append([mode,variant,seed,*old['checks']])
     continue
    rng=np.random.default_rng(seed);torch.manual_seed(seed)
    net=Network(mode).cuda();optimizer=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,12)
    def forward(j):return net(X[j],C[j],hidden[j] if hidden is not None else None)
    for epoch in range(12):
     net.train();order=rng.permutation(len(w))
     for i in range(0,len(order),384):
      j=torch.as_tensor(order[i:i+384],device='cuda');loss=((forward(j)-Y[j]).abs().mean(1)*W[j]).mean()
      optimizer.zero_grad(set_to_none=True);loss.backward()
      torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True);optimizer.step()
     sched.step()
    net.eval()
    with torch.no_grad():
     z=torch.cat([forward(slice(i,i+384)) for i in range(0,len(y),384)])
     err=(z[:1]-forward(slice(0,1))).abs().max().item()
     assert err<.001 and torch.isfinite(z).all(),err
    pred=anchor+scale*z.cpu().numpy()
    checks=[sum(q.numel() for q in net.parameters()),err,float(loss.detach())]
    save(tag,key=src+tag,checks=checks,pred=pred,**{k:v.cpu().numpy() for k,v in net.state_dict().items()})
    rows.append([mode,variant,seed,*checks])
    print('done',tag,checks)
  del hidden
 write('train'+str(card),rows,'model task seed parameters isolation last_batch')
 print('complete')
if __name__=='__main__':run(int(sys.argv[1]))

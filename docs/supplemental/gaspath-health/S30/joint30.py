"""Differential FFN update on the observed and held power paths."""
from seconds_data30 import *
from encode21 import torch,nn,F,net21
import time
def ten(x):return torch.as_tensor(x,dtype=torch.float32,device='cuda')
class Layer(nn.Module):
 def __init__(self,mode):
  super().__init__();self.mode=mode
  self.d=nn.Linear(28,16,bias=False)
  self.u=nn.Linear(768,16,bias=False)
  self.up=nn.Linear(16,768,bias=False)
  self.read=nn.Linear(768,1,bias=False)
  self.head=nn.Sequential(nn.Linear(19+28,192),nn.SiLU(),nn.Linear(192,96),nn.SiLU(),nn.Linear(96,1))
  self.skip=nn.Linear(28,1,bias=False)
  nn.init.zeros_(self.skip.weight)
  nn.init.normal_(self.read.weight,std=.001)
 def forward(self,c,j,flat=False):
  x=c.x[j];a=c.h[j,0];b=c.h[j,1]
  if flat:x=x*0;a=b
  if self.mode=='mlp':return (self.head(torch.cat([x,c.u[j]],1))-self.head(torch.cat([x*0,c.u[j]],1))).flatten()+self.skip(x).flatten()
  if self.mode=='direct':h=(a-b)/c.scale
  else:
   if self.mode=='one':b=torch.zeros_like(a)
   r=self.d(x)+self.u((a-b)/c.scale)
   h=a+.1*c.scale*self.up(r.tanh())
   if self.mode=='one':h=c.tail(h)
   else:h=c.tail(h)-c.tail(b)
   h=h/c.std
  return (self.read(h)+self.skip(x)).flatten()
class Info:
 def __init__(self):
  a,s,y,base,h,p=build()
  x,u=normalized(a)
  tr=a['f']==0;g=a['g'][tr];_,i,n=np.unique(g,return_inverse=True,return_counts=True)
  self.prob=1/n[i]/len(n);self.indices=np.flatnonzero(tr)
  self.x=ten(x);self.u=ten(u);self.y=ten(y-base);self.h=ten(h)
  self.scale=float(np.sqrt((h[tr,0]**2).mean()))
  net=net21(0)
  self.tail=nn.Sequential(net.encoder.block[-1].layer[2],net.encoder.final_layer_norm)
  self.std=float(self.tail(self.h[tr,0]).std())
  self.tag=sig(__file__,D/'seconds_data30.py',D/'seconds.md',R/'second0.npz',R/'second1.npz')
def fit(info,mode,seed):
 name=f'j_{mode}_{seed}';path=R/(name+'.npz');pt=R/(name+'.pt')
 if path.exists():
  z=np.load(path);assert z['sig']==info.tag and pt.exists()
  return z['row'].tolist()
 torch.manual_seed(seed);m=Layer(mode).cuda()
 opt=torch.optim.AdamW(m.parameters(),lr=.0006,weight_decay=.03)
 batches=torch.as_tensor(np.random.default_rng(seed).choice(info.indices,(500,192),p=info.prob),device='cuda')
 for j in batches:
  opt.zero_grad(set_to_none=True);v=m(info,j)
  loss=F.smooth_l1_loss(v,info.y[j],beta=.4)+.04*v.square().mean()
  loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
  opt.step()
 m.eval()
 with torch.no_grad():
  ids=torch.arange(len(info.x),device='cuda')
  y=torch.cat([m(info,j) for j in ids.split(384)])
  assert torch.isfinite(y).all()
  test=abs(m(info,ids[::17],True)).max().item()
  if mode!='one':assert test<1.e-6,test
  row=[sum(t.numel() for t in m.parameters() if t.grad is not None),500,float(loss),test]
  tmp=pt.with_suffix('.partial');torch.save({'sig':info.tag,'weights':m.state_dict()},tmp);tmp.replace(pt)
  cache(name,sig=info.tag,delta=y.cpu().numpy(),row=row)
 print('done',name,row,flush=True)
 return row
def main(card):
 lock=guard('joint'+str(card));info=Info();rows=[]
 jobs=[(m,s) for s in seeds for m in ['paired','one','mlp','direct']]
 for i,(m,s) in enumerate(jobs):
  if i%2==card:rows.append([m,s,*fit(info,m,s)])
 write('fitseconds'+str(card),rows,'method seed parameters steps last_loss zero_error')
 print('COMPLETE joint',card)
if __name__=='__main__':main(int(sys.argv[1]))

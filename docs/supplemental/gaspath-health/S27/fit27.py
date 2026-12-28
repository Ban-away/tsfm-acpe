"""One-way observation branch. The forecast itself is never corrected by its own measurement."""
from base27 import *
from net23 import model,torch
from torch import nn
import time
modes=('inside','outside','blind','small')
def ten(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
def load27():
 a,e=source();w=np.load(O/'aligned.npz')['w'];tot=len(e)
 H=torch.empty((tot,2,8,768),device='cuda');wid=np.empty_like(e)
 for slot,k in enumerate([2,6]):
  for card in range(2):
   z=np.load(R/f'h{k}_{card}.npz');assert np.array_equal(a['t'][card::2],z['t'])
   H[card::2,slot]=ten(z['H']);wid[card::2,slot]=z['width']
 # Features known at the end of each patch. Do not feed the selected 96s amplitude to the 32s readout.
 x=[]
 for end in [96,160]:
  p=w[:,:end,1];v=p[:,64:]-p[:,56:64].mean(1,keepdims=True)
  d=np.column_stack([p[:,56:64].mean(1),w[:,56:64,6].mean(1),w[:,56:64,7].mean(1),np.std(p[:,:64],1),
        v[:,-8:].mean(1),np.ptp(v,1),np.mean(abs(v),1),np.mean(abs(np.diff(v,axis=1)),1)])
  d[:,3:]=np.arcsinh(d[:,3:]/np.array([10,40,40,40,3]))
  x.append(d)
 x=np.stack(x,1)
 base=np.repeat(x[:,:,None],8,axis=2)
 y=w[:,:64,-8:];y-=y.mean(2,keepdims=True)
 spread=np.log(.02+np.std(y,axis=1))
 X=np.concatenate([base,np.repeat(spread[:,None,:,None],2,axis=1),np.log(.02+wid)[...,None]],-1)
 fit=a['f']==0
 sd=X[fit].std((0,1,2)).clip(.02)
 X=((X-X[fit].mean((0,1,2)))/sd).clip(-5,5)
 # Keep the history-based width out of the shallow version.
 X=np.concatenate([X,np.broadcast_to(np.array([-1,1])[None,:,None,None],(*X.shape[:-1],1))],-1)
 return a,ten(e).flatten(0,1),H.flatten(0,1),ten(X).flatten(0,1),wid
def peers(e):
 eye=torch.eye(8,device=e.device,dtype=e.dtype)
 mask=1-eye
 other=e[:,None,:]*mask
 return (other-other.sum(-1,keepdim=True)/7)*mask
class Readout(nn.Module):
 def __init__(self,mode):
  super().__init__();self.mode=mode;self.small=mode=='small'
  dim=10 if self.small else 768
  self.mixer=nn.Linear(dim,16,bias=False)
  self.merge=nn.Linear(16+4+dim*(self.small),12)
  if not self.small:
   self.update=nn.Linear(12,768,bias=False)
   nn.init.normal_(self.update.weight,std=.01)
  self.output=nn.Linear(12 if self.small else 768,1)
  nn.init.normal_(self.output.weight,std=.002)
  nn.init.constant_(self.output.bias,-.5)
 def forward(self,h,x,e,tower):
  ff,ln=tower
  if self.small:z=torch.cat([x[:,:,:9],x[:,:,-1:]],-1)
  else:z=ff.layer_norm(h)
  a=self.mixer(z).tanh()
  score=a@a.transpose(-1,-2)/4.
  att=score.masked_fill(torch.eye(8,device=h.device,dtype=torch.bool),float('-inf')).softmax(-1)
  d=peers(e)
  if self.mode=='blind':d=d*0.
  amp=torch.log1p(abs(d)/.08)
  V=torch.stack([(d/.15).asinh(),amp,amp.square()/4,(amp>1.).float()],-1)
  u=(V*att[...,None]).sum(2)
  parts=[a,u]+([z] if self.small else [])
  c=self.merge(torch.cat(parts,-1)).tanh()
  if self.small:y=c
  else:
   upd=self.update(c)
   if self.mode=='outside':y=ln(ff(h)+upd)
   else:y=ln(ff(h+upd))
  raw=self.output(y).squeeze(-1)
  return .10*torch.exp(-.4+3.1*torch.tanh(raw/3.1))
def batches(g,f,seed):
 idx=np.flatnonzero(f==0);_,inv,n=np.unique(g[idx],return_inverse=True,return_counts=True)
 rng=np.random.default_rng(seed)
 prob=(1/n[inv]);prob/=prob.sum()
 for _ in range(520):
  sel=rng.choice(idx,size=160,replace=True,p=prob)
  yield torch.as_tensor(2*sel+rng.integers(0,2,len(sel)),device='cuda')
def jobs():
 return [(m,s) for s in seeds for m in modes]
def work(card):
 guard=lock('train'+str(card));start=time.time()
 net=model()
 tower=nn.Sequential(net.encoder.block[-1].layer[2],net.encoder.final_layer_norm)
 tower.requires_grad_(False).eval()
 a,e,H,X,wid=load27();n=len(e)
 ix=torch.arange(n,device='cuda')
 print('prepared',card,H.shape,torch.cuda.max_memory_allocated()//2**20)
 key=sig(__file__,O/'short.npz',D/'encode27.py',D/'protocol.md')
 for mnum,(name,seed) in enumerate(jobs()):
  if mnum%2!=card:continue
  label=name+str(seed);path=R/(label+'.npz');pt=R/(label+'.pt')
  if path.exists():
   assert pt.exists() and np.load(path)['sig']==key;print('cached',label);continue
  torch.manual_seed(seed)
  m=Readout(name).cuda();nparam=sum(p.numel() for p in m.parameters())
  opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01)
  for step,b in enumerate(batches(a['g'],a['f'],seed)):
   out=m(H[b],X[b],e[b],tower)
   loss=(out.log()+abs(e[b])/out).mean()
   opt.zero_grad(set_to_none=True);loss.backward()
   torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
   opt.step()
   if step%200==0:print(label,step,float(loss.detach()),round(time.time()-start))
  m.eval()
  with torch.no_grad():
   out=torch.cat([m(H[b],X[b],e[b],tower) for b in ix.split(768)])
   assert out.isfinite().all() and (out>0).all()
   b=ix[::201];u=e[b]
   err=0.
   for i in range(8):
    delta=torch.eye(8,device='cuda')[i]*2-.25
    diff=(m(H[b],X[b],u+delta,tower)[:,i]-out[b,i]).abs().max()
    err=max(err,float(diff))
   assert err<.0002,err
   tmp=pt.with_suffix('.tmp');torch.save({'signature':key,'weights':m.state_dict()},tmp);tmp.replace(pt)
   save(path,sig=key,scale=out.cpu().numpy().reshape(-1,2,8),params=nparam,self_error=err)
   print('saved',label,nparam,err,round(time.time()-start))
 print('COMPLETE',card)
if __name__=='__main__':work(int(sys.argv[1]))

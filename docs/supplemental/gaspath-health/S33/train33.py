from core33 import *
from encode21 import torch,net21,nn,F
seeds=[42,123,789]
class Write(nn.Module):
 def __init__(self,mode):
  super().__init__()
  self.mode=mode
  self.head=nn.Sequential(nn.Linear(768,8,bias=False),nn.Tanh())
  self.mix=nn.Sequential(nn.Linear(18,16),nn.Tanh(),nn.Linear(16,10))
  self.project=nn.Linear(2,768 if mode in ['inside','sym','drive'] else 1,bias=False)
  nn.init.normal_(self.project.weight,std=.015)
 def forward(self,h,v,native):
  s=v
  if self.mode=='sym':s=torch.stack([v.sum(1),torch.zeros_like(v[:,0])],1)
  q=self.head(F.layer_norm(h,(768,)))
  if self.mode in ['drive','small']:q=q*0
  z=self.mix(torch.cat([q,torch.asinh(s.flatten(1))],1)).reshape(-1,2,5)
  a=torch.softmax(z,dim=-1)
  values=(s*a).sum(2)
  if self.mode=='sym':values=values[:,0:1].repeat(1,2)*.5
  edit=self.project(torch.asinh(values))
  if edit.shape[1]==1:y=edit[:,0]
  else:y=native(h+edit)-native(h)
  return .4*torch.tanh(y/.4)
def decoder(m):
 ff=m.encoder.block[-1].layer[2]
 q=list(m.chronos_config.quantiles).index(.5)
 def call(h):
  z=m.encoder.final_layer_norm(ff(h))
  return m.output_patch_embedding(z).reshape(-1,21,16)[:,q].mean(1)
 return call
def run(card):
 guard=lock('train'+str(card));d=get();P=dict(np.load(R/'pred.npz'))
 V=np.load(R/'design.npz')['V']
 tr=d['p']==0;ids=np.flatnonzero(tr);g=d['g'][tr]
 _,inv,n=np.unique(g,return_inverse=True,return_counts=True)
 ten=lambda x:torch.as_tensor(x,device='cuda',dtype=torch.float32)
 assert np.array_equal(ids,np.arange(len(g)))
 w=ten(len(g)/n[inv]/len(n));v=ten(V);Y=ten(d['y']);rows=[]
 # Balance cards, only one working process on each device.
 tasks=[(0,['inside','sym','drive','outside','small']),(1,['inside','outside'])]
 if card==0:tasks=[(0,['inside','sym','outside'])]
 else:tasks=[(1,['inside','outside']),(0,['drive','small'])]
 for rd,modes in tasks:
  m=net21(rd);native=decoder(m)
  with np.load(R/f'cache{rd}.npz') as c:H=ten(c['H'][:,2].copy())
  for mode in modes:
   base=ten(P['filter' if mode=='small' else 'random' if rd else 'prior'])
   for rate in [1,3]:
    for seed in seeds:
     tag=('r' if rd else '')+mode+str(rate)+'_'+str(seed);out=R/(tag+'.npz')
     key=sig(__file__,D/'training.md',D/'core33.py',R/'pred.npz',R/'design.npz')+tag
     if out.exists():
      prev=np.load(out);assert str(prev['signature'])==key
      rows.append([tag,*prev['checks']]);continue
     torch.manual_seed(seed);rng=np.random.default_rng(seed)
     op=Write(mode).cuda()
     opt=torch.optim.AdamW(op.parameters(),lr=.001*rate,weight_decay=.01)
     with torch.no_grad():
      zero=float(op(H[:24],v[:24]*0,native).abs().max())
      assert zero<2.e-5,zero
     for epoch in range(9):
      order=rng.permutation(ids)
      for k in range(0,len(ids),256):
       j=torch.as_tensor(order[k:k+256],device='cuda')
       pred=base[j]+op(H[j],v[j],native)
       loss=(F.smooth_l1_loss(pred,Y[j],reduction='none',beta=.15)*w[j]).mean()
       opt.zero_grad(set_to_none=True);loss.backward()
       torch.nn.utils.clip_grad_norm_(op.parameters(),1.)
       opt.step()
     with torch.no_grad():
      op.eval()
      shift=torch.cat([op(H[i:i+768],v[i:i+768],native) for i in range(0,len(v),768)])
      y=base+shift
      z=op(H[:24],v[:24]*0,native).abs().max().item()
      check=[sum(x.numel() for x in op.parameters()),z,float(shift.abs().mean()),float(shift.abs().max())]
      assert torch.isfinite(y).all() and z<2.e-5 and check[-1]<=.40001
     save(tag,pred=y.cpu().numpy(),checks=check,signature=key,**{k:v0.detach().cpu().numpy() for k,v0 in op.state_dict().items()})
     rows.append([tag,*check]);print('done',tag,check,flush=True)
  del native,m,H
 write('train'+str(card),rows,'trial parameters zero mean_shift max_shift')
 print('complete',card)
if __name__=='__main__':run(int(sys.argv[1]))

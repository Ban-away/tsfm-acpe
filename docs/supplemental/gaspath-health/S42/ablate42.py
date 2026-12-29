"""Targeted ablations. Only the new path is altered. Existing weights and caches are reused."""
import relation42 as rr
from relation42 import *
class Alternative(Bridge):
 def __init__(self,mode):
  super().__init__(mode)
  if mode=='output':
   self.mix[-1]=nn.Linear(24,16,bias=False)
   nn.init.zeros_(self.mix[-1].weight)
 def forward(self,m,z,u,s,weights=False):
  rms=z.square().mean(-1,keepdim=True).sqrt().clamp_min(1.e-9)
  x=torch.tanh(self.q(torch.zeros_like(z) if self.mode=='fixed' else z/rms)+self.role+self.horizon)
  a=self.mix(torch.cat([x,torch.zeros_like(x)],-1))
  if self.mode=='fixed':
   y=unpack(points(m,end42(m,z+a*rms),u,s))
  else:
   assert self.mode=='output'
   h=end42(m,z)
   v=m.output_patch_embedding(h).reshape(*h.shape[:-1],m.num_quantiles,16)
   p=v[...,m.chronos_config.quantiles.index(.5),:]+a
   y=unpack(m.instance_norm.inverse(p.reshape(-1,48),(u.reshape(-1,1),s.reshape(-1,1))).reshape(-1,3,48))
  return (y,torch.zeros_like(x[...,0])) if weights else y
if __name__=='__main__':
 card=int(sys.argv[1]);assert torch.cuda.device_count()==1 and card in (0,1)
 lock=guard(f'ablation{card}');d=data()
 rr.Bridge=Alternative;rr.seeds=list(range(420,425))
 rr.train(d,'pre',[['fixed','output'][card]])
 if card==1:
  rr.Bridge=Bridge;rr.seeds=[422,423,424];torch.cuda.empty_cache()
  rr.train(d,'single',['self'])
 print('done')

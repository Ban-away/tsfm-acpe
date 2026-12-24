"""Time-ordered healthy response correction experiment."""
from pathlib import Path
import os,sys,json
os.environ['HF_HUB_OFFLINE']='1'
import numpy as np, h5py, torch
from torch import nn
from chronos import Chronos2Pipeline
torch.manual_seed(23);torch.set_num_threads(3)
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path("D:/Development/paper")
out=Path(__file__).resolve().parent
class LowRank(nn.Module):
    def __init__(self, layer, rank=8):
        super().__init__();self.base=layer.requires_grad_(False)
        self.A=nn.Linear(layer.in_features,rank,bias=False)
        self.B=nn.Linear(rank,layer.out_features,bias=False)
        nn.init.zeros_(self.B.weight)
    def forward(self,x):
        return self.base(x)+2.*self.B(self.A(x))

import time,itertools,copy
torch.set_float32_matmul_precision('highest')
torch.backends.cudnn.allow_tf32=True

base=Path('../dyn_1360226')
from types import MethodType
from chronos.chronos2.layers import AttentionOutput
def fast(self,hidden_states,attention_mask,output_attentions=False):
 n,t,d=hidden_states.shape
 h=hidden_states.view(n//4,4,t,d).transpose(1,2).reshape(-1,4,d)
 h=h+self.self_attention(self.layer_norm(h),mask=None)[0]
 return AttentionOutput(hidden_states=h.reshape(n//4,t,4,d).transpose(1,2).reshape(n,t,d),attn_weights=None)
def load(f):
 a=np.load(base/(f+'.npz'));meta=np.load(base/(f+'.meta.npz'))
 u=a['info'];x=a['X'];y=(a['Y']-meta['ym'])/meta['sy']
 tr,va,te=[np.flatnonzero(u[:,0]==i) for i in range(3)]
 assert np.array_equal(u[np.r_[va,te]],meta['info'])
 x-=meta['center'][None,:,None];x/=meta['sd'][None,:,None]
 curr=x[:,:,-1].astype('d')
 poly=np.column_stack([np.ones(len(x))]+[curr[:,ids].prod(1) for k in [1,2,3] for ids in itertools.combinations_with_replacement(range(4),k)])
 res=y-poly@meta['beta']
 assert np.allclose(res[np.r_[va,te]],np.load(base/(f+'.static.npy')),atol=1.e-6)
 return x,res,meta['scale'],tr,va,te
def encode_first(f):
 t=time.time()
 x,res,sc,tr,va,te=load(f)
 tr0=np.random.default_rng(42).choice(tr,3000,replace=False)
 order=np.r_[tr0,va,te];np.save(f+'.order.npy',order)
 model=Chronos2Pipeline.from_pretrained("/root/autodl-tmp/models/amazon/chronos-2",device_map="cuda",local_files_only=True).model.eval()
 def encode(v):
  gid=torch.arange(len(v),device='cuda').repeat_interleave(4)
  return model.encode(context=v.flatten(0,1),group_ids=gid,num_output_patches=1)[0].last_hidden_state
 with torch.no_grad():
  q=torch.tensor(x[tr0[:4]],device='cuda');ref=encode(q)
  for b in model.encoder.block:b.layer[1].forward=MethodType(fast,b.layer[1])
  v2=encode(q)
  print("fp32 check",float((ref-v2).abs().max()),flush=True)
  assert torch.allclose(ref,v2,atol=.0001,rtol=.0001)
  assert torch.isfinite(torch.from_numpy(x)).all()
  model.encoder.block=model.encoder.block[:8]
  model.encoder.final_layer_norm=nn.Identity()
  print(f,len(order),'start',flush=True)
  cache=np.memmap(f+'.tmp',mode='w+',dtype=np.int16,shape=(len(order),4,10,768))
  with torch.autocast("cuda",dtype=torch.bfloat16):
   for i in range(0,len(order),160):
    v=torch.tensor(x[order[i:i+160]],device="cuda")
    h=encode(v).reshape(len(v),4,10,768)
    cache[i:i+len(v)]=h.bfloat16().view(torch.int16).cpu().numpy()
    if i%40000==0:print(f,i,time.time()-t,flush=True)
  cache.flush();del cache
 Path(f+'.tmp').rename(f+'.cache')
 print(f,'done',time.time()-t,flush=True)
if __name__=='__main__':
 for f in sys.argv[1:]:encode_first(f)

from base21 import *
import torch
from torch import nn
import torch.nn.functional as F
from chronos.chronos2 import Chronos2Model
torch.set_num_threads(1)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_math_sdp(True)
def net21(rd):
 m=Chronos2Model.from_pretrained('models/chronos-2',local_files_only=True)
 if rd:
  torch.manual_seed(seeds[rd-1]);m=Chronos2Model(m.config)
 return m.cuda().eval().requires_grad_(False)
def finish(net,state):return net.encoder.final_layer_norm(net.encoder.block[-1].layer[2](state))
@torch.no_grad()
def encode(net,x,native=False):
 B=len(x);C=3
 u=torch.as_tensor(x,device='cuda',dtype=torch.float32).transpose(1,2).reshape(-1,64)
 z=net.instance_norm(u)[0]
 tm=torch.arange(-64,0,device='cuda').float().expand_as(u)/net.chronos_config.time_encoding_scale
 b=net.input_patch_embedding(torch.cat([v.reshape(-1,4,16) for v in (tm,z,torch.ones_like(u))],2))
 p=torch.arange(4,device='cuda')
 mask=torch.zeros(1,1,4,4,device='cuda').masked_fill((p[None,:]>p[:,None]),-torch.inf)
 if native:
  ids=torch.arange(B,device='cuda').repeat_interleave(C)
  gm=net.encoder._construct_and_invert_group_time_mask(ids,torch.ones(B*C,4,device='cuda'),b.dtype)
 else:gm=torch.zeros(1,1,C,C,device='cuda')
 for num,layer in enumerate(net.encoder.block):
  if native:
   b=layer(b,position_ids=p[None].float(),attention_mask=mask,group_time_mask=gm)[0]
  else:
   b=layer.layer[0](b,position_ids=p[None].float(),attention_mask=mask)[0]
   h=b.reshape(B,C,4,-1).transpose(1,2).reshape(B*4,C,-1)
   g=layer.layer[1];u=g.layer_norm(h)
   h=h+g.self_attention(u,mask=gm)[0]
   if num==11:
    # s is the original power token after group attention and before the FFN.
    s=h.reshape(B,4,C,-1)[:,-1,0];v=u.reshape(B,4,C,-1)[:,-1].mean(1)
    return s,v,finish(net,s)
   b=layer.layer[2](h.reshape(B,4,C,-1).transpose(1,2).reshape(B*C,4,-1))
 return net.encoder.final_layer_norm(b[::C,-1])
def main(job):
 lock=guard('encode'+str(job))
 data=load();x=data['h'];x=x-x[:,-1:]
 tr=data['period']==0
 rows=[]
 for rd in ([0,3] if job==0 else [1,2]):
  path=R/f'enc{rd}.npz'
  sig=hashlib.sha256(x.tobytes()+Path(__file__).read_bytes()+bytes([rd])).hexdigest()
  if path.exists():
   with np.load(path) as old:
    assert old['sig']==sig
    rows.append([rd,len(x),float(old['err']),float(old['scale'])])
   continue
  net=net21(rd)
  states=[];values=[];ends=[]
  for j in range(0,len(x),192):
   s,v,b=encode(net,x[j:j+192])
   states.append(s.cpu().numpy());values.append(v.cpu().numpy());ends.append(b.cpu().numpy())
  s=np.vstack(states);v=np.vstack(values);b=np.vstack(ends)
  pick=np.linspace(0,len(x)-1,24,dtype=int)
  err=abs(encode(net,x[pick],True).cpu().numpy()-b[pick]).max()
  assert np.isfinite(s).all() and np.isfinite(b).all() and np.isfinite(v).all() and err<2e-5
  scale=np.sqrt(np.mean(s[tr]**2))
  # Fixed subspace shared by all encoders, no target information.
  P=np.linalg.qr(np.random.default_rng(2021).normal(size=(768,96)))[0].astype('f')
  q=v@P;u=b@P
  def norm(t):return np.clip((t-t[tr].mean(0))/np.maximum(t[tr].std(0),1e-6),-5,5)
  cache(f'enc{rd}',s=s,q=norm(q),u=norm(u),scale=scale,sig=sig,err=err,b=b)
  rows.append([rd,len(x),err,scale]);print('done',rd,len(x),err,scale)
  del net
 write('encoder'+str(job),rows,'encoder windows native_error rms')
 print('COMPLETE',job)
if __name__=='__main__':main(int(sys.argv[1]))

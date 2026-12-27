from base20 import *
import torch
import torch.nn.functional as F
from chronos.chronos2 import Chronos2Model
torch.set_num_threads(1)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_math_sdp(True)
@torch.inference_mode()
def encode(net,x,native=False):
 B=len(x);C=5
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
 for layer in net.encoder.block:
  if native:
   b=layer(b,position_ids=p[None].float(),attention_mask=mask,group_time_mask=gm)[0]
  else:
   b=layer.layer[0](b,position_ids=p[None].float(),attention_mask=mask)[0]
   h=b.reshape(B,C,4,-1).transpose(1,2).reshape(B*4,C,-1)
   g=layer.layer[1]
   h=h+g.self_attention(g.layer_norm(h),mask=gm)[0]
   b=layer.layer[2](h.reshape(B,4,C,-1).transpose(1,2).reshape(B*C,4,-1))
 return F.normalize(net.encoder.final_layer_norm(b[:,-1]),dim=-1).reshape(B,C*768).cpu().numpy()
def main(job):
 lock=guard('enc'+str(job))
 a,h,T=load()
 x=h-h[:,-1:];rows=[]
 net=Chronos2Model.from_pretrained('models/chronos-2',local_files_only=True)
 cfg=net.config
 for rd in ([0,3] if job==0 else [1,2]):
  path=R/f'emb{rd}.npy'
  if rd:
   torch.manual_seed([0,42,123,789][rd]);net=Chronos2Model(cfg)
  net=net.cuda().eval().requires_grad_(False)
  if not path.exists():
   tmp=path.with_suffix('.tmp.npy')
   z=np.lib.format.open_memmap(tmp,mode='w+',dtype='float32',shape=(len(a),3840))
   for j in range(0,len(a),128):z[j:j+128]=encode(net,x[j:j+128])
   z.flush();tmp.replace(path)
  z=np.load(path,mmap_mode='r')
  pick=np.linspace(0,len(a)-1,12,dtype=int)
  err=abs(z[pick]-encode(net,x[pick],True)).max()
  assert z.shape==(len(a),3840) and np.isfinite(z).all() and err<2e-5
  rows.append([rd,len(z),err]);print('done',rd,len(z),err)
 write('check'+str(job),rows,'encoder windows native_error')
 print('COMPLETE',job)
if __name__=='__main__':main(int(sys.argv[1]))

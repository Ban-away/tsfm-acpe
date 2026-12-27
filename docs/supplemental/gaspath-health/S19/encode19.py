from common19 import *
from chronos.chronos2 import Chronos2Model
import torch
import torch.nn.functional as F
torch.set_num_threads(1)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_math_sdp(True)
@torch.inference_mode()
def encode(net,x,mode):
 B=len(x);C=4 if mode=='sync' else 8
 u=torch.as_tensor(x[:,:C],device='cuda').reshape(B*C,48)
 z=net.instance_norm(u)[0]
 tm=torch.arange(-48,0,device='cuda').float().expand_as(u)/net.chronos_config.time_encoding_scale
 b=net.input_patch_embedding(torch.cat([v.reshape(B*C,3,16) for v in (tm,z,torch.ones_like(u))],2))
 p=torch.arange(3,device='cuda')
 mask=torch.zeros(1,1,3,3,device='cuda').masked_fill((p[None,:]>p[:,None]),-torch.inf)
 gm=torch.full((1,1,C,C),-torch.inf,device='cuda');gm[:,:,:4,:4]=0
 if C==8:
  gm[:,:,4:,4:]=0
  gm[:,:,:2,2:4]=gm[:,:,:2,6:8]=-np.log(2)
 for layer in net.encoder.block:
  b=layer.layer[0](b,position_ids=p[None].float(),attention_mask=mask)[0]
  # Treat event and patch index as independent batch dimensions.
  h=b.reshape(B,C,3,-1).transpose(1,2).reshape(B*3,C,-1)
  g=layer.layer[1]
  h=h+g.self_attention(g.layer_norm(h),mask=gm)[0]
  b=layer.layer[2](h.reshape(B,3,C,-1).transpose(1,2).reshape(B*C,3,-1))
 return F.normalize(net.encoder.final_layer_norm(b[:,-1]),dim=-1).reshape(B,C,768)[:,:4].cpu().numpy()
@torch.inference_mode()
def native(net,x):
 B=len(x);u=torch.as_tensor(x[:,:4],device='cuda').reshape(-1,48)
 z=net.instance_norm(u)[0]
 tm=torch.arange(-48,0,device='cuda').float().expand_as(u)/net.chronos_config.time_encoding_scale
 b=net.input_patch_embedding(torch.cat([v.reshape(-1,3,16) for v in (tm,z,torch.ones_like(u))],2))
 p=torch.arange(3,device='cuda');mask=torch.zeros(1,1,3,3,device='cuda').masked_fill((p[None,:]>p[:,None]),-torch.inf)
 ids=torch.arange(B,device='cuda').repeat_interleave(4)
 gm=net.encoder._construct_and_invert_group_time_mask(ids,torch.ones(B*4,3,device='cuda'),b.dtype)
 for layer in net.encoder.block:
  b=layer(b,position_ids=p[None].float(),attention_mask=mask,group_time_mask=gm)[0]
 return F.normalize(net.encoder.final_layer_norm(b[:,-1]),dim=-1).reshape(B,4,768).cpu().numpy()
def run(worker):
 lock=guard('embed'+str(worker))
 net=Chronos2Model.from_pretrained('models/chronos-2',local_files_only=True)
 cfg=net.config
 for rd in ([0,3] if worker==0 else [1,2]):
  if rd:
   torch.manual_seed([0,42,123,789][rd]);net=Chronos2Model(cfg)
  net=net.cuda().eval().requires_grad_(False)
  for H in [96,32]:
   v,a,i,t,_,_=data(H);xx=clocks(v,i[:17],t[:17],'sync')
   ref=encode(net,xx,'sync')
   err=[np.max(abs(ref-oth)) for oth in (native(net,xx),encode(net,xx,'zero'))]
   print('equivalence',H,rd,*err);assert max(err)<2e-5
   kinds=['sync','stage','fixed','reverse','wrong'] if not rd else ['sync','stage']
   check=[]
   for mode in kinds:
    path=R/f'emb{H}_{rd}_{mode}.npy'
    if path.exists():
     z=np.load(path,mmap_mode='r')
     assert z.shape==(len(i),4,768) and np.isfinite(z).all()
    else:
     tmp=path.with_suffix('.tmp.npy')
     z=np.lib.format.open_memmap(tmp,mode='w+',dtype='float32',shape=(len(i),4,768))
     xx=clocks(v,i,t,mode)
     for l in range(0,len(i),96):
      z[l:l+96]=encode(net,xx[l:l+96],mode)
     z.flush();assert np.isfinite(z).all()
     tmp.replace(path)
    x1=clocks(v,i[:1],t[:1],mode);batch=np.max(abs(z[0]-encode(net,x1,mode)[0]))
    assert batch<2e-5
    check.append([H,rd,mode,len(i),*err,batch])
    print('done',H,rd,mode,len(i))
   write(f'check{H}_{rd}',check,'window seed_index variant count native zero singleton')
 print('COMPLETE',worker)
if __name__=='__main__':run(int(sys.argv[1]))

from data10 import *
import torch,time
from chronos.chronos2 import Chronos2Model
import torch.nn.functional as F
torch.set_num_threads(1)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_math_sdp(True)
grid=np.array([2,4,8,12,16,20,24,32,40,48,56,64,80,96])
delay=[0,3,7,14]
@torch.inference_mode()
def encode(rd):
 guard=lock('enc'+str(rd))
 dest=R/f'enc{rd}.npz'
 sig=hashlib.sha256(Path(__file__).read_bytes()+(D/'data10.py').read_bytes()+raw.tobytes()).hexdigest()
 if dest.exists():
  assert np.load(dest)['sig'].item()==sig;return
 torch.manual_seed(20261227)
 m=Chronos2Model.from_pretrained('models/chronos-2',local_files_only=True)
 if rd:
  torch.manual_seed(20261227+rd);m=Chronos2Model(m.config)
 m=m.cuda().eval().requires_grad_(False)
 ids,X,_,_,_=view(32)
 wide=raw[ids,192:353][:,:,[0,1,6,7]]
 rows=np.array([(i,j) for i in range(len(ids)) for j in grid if j<=32 or tb.limit.iloc[ids[i]]>96])
 unique,inv=np.unique(np.stack([np.repeat(rows[:,0],4),(rows[:,1,None]-delay).flatten()],1),axis=0,return_inverse=True)
 inv=inv.reshape(-1,4)
 assert np.all(unique[:,1]>=-12)
 history=wide[unique[:,0,None],64+unique[:,1,None]+np.arange(-47,1)]
 assert np.isfinite(history).all()
 def trunk(a):
  x=torch.tensor(a.transpose(0,2,1),device='cuda',dtype=torch.float32).reshape(-1,48)
  v=x-x[:,-1:]
  z=m.instance_norm(v)[0]
  tm=torch.arange(-48,0,device=x.device).float().expand_as(x)/m.chronos_config.time_encoding_scale
  patch=torch.cat([k.reshape(-1,3,16) for k in (tm,z,torch.ones_like(x))],-1)
  b=m.input_patch_embedding(patch)
  p=torch.arange(3,device=x.device)
  mask=torch.zeros(1,1,3,3,device=x.device).masked_fill(p[None,:]>p[:,None],torch.finfo(x.dtype).min)
  g=torch.arange(len(a),device=x.device).repeat_interleave(4)
  gm=m.encoder._construct_and_invert_group_time_mask(g,torch.ones(len(b),3,device=x.device),b.dtype)
  for layer in m.encoder.block[:-1]:
   b=layer(b,position_ids=p[None].float(),attention_mask=mask,group_time_mask=gm)[0]
  block=m.encoder.block[-1]
  last=block.layer[0](b,position_ids=p[None].float(),attention_mask=mask)[0]
  return last[:,-1].reshape(-1,4,768),block(b,position_ids=p[None].float(),attention_mask=mask,group_time_mask=gm)[0][:,-1].reshape(-1,4,768)
 def finish(q,past=None,mode='vanilla'):
  # Each event is an independent attention sequence; four present queries are retained.
  a=q if past is None else torch.cat([q,past[:,:2]],1)
  block=m.encoder.block[-1];att=block.layer[1]
  mask=a.new_zeros(1,1,len(a[0]),len(a[0]))
  if past is not None:
   if mode=='directed':mask[:,:,2:4,4:]=torch.finfo(a.dtype).min
   if mode=='replace':mask[:,:,:2,:2]=torch.finfo(a.dtype).min;mask[:,:,2:4,4:]=torch.finfo(a.dtype).min
  out=att.self_attention(att.layer_norm(a),mask=mask)[0]
  return block.layer[2]((a+out)[:,:4])
 st=time.time()
 h,r=trunk(history[:12])
 err=(finish(h)-r).abs().max().item()
 batch=(h[0]-trunk(history[:1])[0][0]).abs().max().item()
 assert torch.allclose(finish(h),r,atol=.002,rtol=.0002) and batch<.01
 print('check',rd,len(rows),len(history),err,batch,flush=True)
 bank=torch.cat([trunk(history[i:i+128])[0] for i in range(0,len(history),128)])
 # Fixed projections are identical in all comparisons.
 proj=torch.tensor(np.linalg.qr(np.random.default_rng(12873).standard_normal((768,96)))[0],device='cuda',dtype=torch.float32)
 result={}
 for mode,k in [('vanilla',0),('directed',0),('directed',1),('directed',2),('directed',3),('all',2),('replace',2)]:
  parts=[]
  for j in range(0,len(rows),256):
   pick=inv[j:j+256]
   z=finish(bank[pick[:,0]],None if mode=='vanilla' else bank[pick[:,k]],mode)
   parts.append((F.normalize(m.encoder.final_layer_norm(z),dim=-1)@proj).reshape(len(pick),-1).cpu().numpy())
  result[mode+str(delay[k])]=np.vstack(parts)
 assert all(np.isfinite(v).all() for v in result.values())
 atomic(dest,sig=sig,ids=ids,rows=rows,err=err,batch=batch,**result)
 print('COMPLETE',rd,len(history),time.time()-st)
if __name__=='__main__':encode(int(sys.argv[1]))

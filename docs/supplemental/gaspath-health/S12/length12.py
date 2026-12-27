from samples12 import *
import torch
from chronos.chronos2 import Chronos2Model
torch.set_num_threads(1)
def inputs(w):
 temp=w[:,:,10:]
 mean=temp.mean(2)
 speed=w[:,:,4]/np.sqrt(((w[:,:,6]+w[:,:,7])/2+273.15)/288.15)
 c=np.stack([w[:,:,1],speed,w[:,:,5]*1000,mean],2)
 return np.concatenate([c,temp-mean[:,:,None]],2)
def restrict(mask,mode,width):
 if mode in ['separate','full','raw']:return mask
 v=torch.arange(mask.shape[-1],device=mask.device)%width
 # Common queries cannot use local keys. Local queries can use
 # the common block, but cannot copy other probes in the isolated arm.
 common=v<4
 ban=common[:,None]&~common[None,:]
 if mode in ('isolated','no_mech'):
  ban=ban|(~common[:,None]&~common[None,:]&(v[:,None]!=v[None,:]))
 return mask.masked_fill(ban,torch.finfo(mask.dtype).min)
@torch.inference_mode()
def run(seed):
 guard=lock('length'+str(seed))
 a=np.load(R/'panel.npz');w=a['w'][:,64:128] if seed==0 else a['w'][:,:128]
 x=inputs(w)
 sig=hashlib.sha256(w.tobytes()+Path(__file__).read_bytes()).hexdigest()
 torch.manual_seed(1276+seed)
 m=Chronos2Model.from_pretrained('models/chronos-2',local_files_only=True)
 m=m.cuda().eval()
 fn=m.encoder._construct_and_invert_group_time_mask
 def pred(z,mode):
  n,L,width=z.shape
  v=z-z[:,-8:].mean(1,keepdims=True)
  c=torch.tensor(v.transpose(0,2,1),device='cuda',dtype=torch.float32).reshape(-1,L)
  g=torch.arange(n,device=c.device).repeat_interleave(width)*2
  if mode=='separate':g+=(torch.arange(len(g),device=c.device)%width>=4).long()
  if seed:
   lane=torch.arange(len(c),device=c.device)%width
   g=torch.arange(n,device=c.device).repeat_interleave(width)*20
   if mode=='selflocal':g+=torch.where(lane>=4,lane,0)
   if mode=='group_mech':g+=torch.where(lane>=3,lane,0)
   if mode=='no_mech':g+=(lane<3).long()
  if mode=='uni':g=torch.arange(len(c),device=c.device)
  def masked(*args,**kwargs):return restrict(fn(*args,**kwargs),mode,width)
  m.encoder._construct_and_invert_group_time_mask=masked if mode in ('directed','isolated','no_mech') else fn
  y=m(context=c,group_ids=g,num_output_patches=6 if not seed else 8).quantile_preds
  y=y[:,list(m.chronos_config.quantiles).index(.5),:].cpu().numpy().reshape(n,width,-1).transpose(0,2,1)
  assert np.isfinite(y).all()
  if mode=='raw':return y[:,:,3:]
  b=y[:,:,4:]
  return y[:,:,3:4]+b-b.mean(2,keepdims=True)
 for mode in ['isolated','full','uni','raw'] if not seed else ['selflocal','no_mech']:
  path=R/f'length{seed}_{mode}.npz'
  if path.exists():
   assert np.load(path)['sig'].item()==sig;continue
  u=np.concatenate([x[:,:,:3],w[:,:,10:]],2) if mode=='raw' else x
  out=np.vstack([pred(u[j:j+8],mode) for j in range(0,len(u),8)])
  err=abs(pred(u[:1],mode)-out[:1]).max()
  assert err<.005,err
  if mode in ('directed','isolated'):
   z=u[:3].copy();z[:,:,4:]=0
   diff=abs(pred(z,mode).mean(2)-out[:3].mean(2)).max()
   assert diff<.001,diff
  atomic(path,out=out,sig=sig,batch=err)
  print('done',seed,mode,len(out),float(err))
if __name__=='__main__':run(int(sys.argv[1]))

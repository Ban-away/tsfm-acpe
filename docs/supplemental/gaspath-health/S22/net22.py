from base22 import *
import torch
from chronos.chronos2 import Chronos2Model
torch.set_num_threads(1)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_flash_sdp(False)
def make(w,plain):
 p=w[:,:,1]
 drive=[p] if plain else [p,smooth(p,4),smooth(p,16)]
 a=np.concatenate([np.stack(drive,2),channels(w)],2)
 a[:,64:,len(drive):]=np.nan
 return a-a[:,56:64].mean(1,keepdims=True)
def modify(mask,mode,width):
 if mode in ('power','full'):return mask
 r=torch.arange(mask.shape[-1],device=mask.device)%width
 q=r[:,None];k=r[None,:]
 mask=mask.masked_fill((q<6)&(k>=6),torch.finfo(mask.dtype).min)
 if mode=='split':return mask
 gain=np.log(2.)*(-1 if mode=='reverse' else 1)
 # shaft and pressure read the faster condition, mean and deviations the slower one
 bias=gain*(((q==3)|(q==4)).float()-(q>=5).float())*((k==1).float()-(k==2).float())
 return mask+bias
def source():
 short=thin(32);long=thin(96)
 ids=np.union1d(short,long)
 return ids,np.where(np.isin(ids,long),6,2)
@torch.inference_mode()
def run(worker):
 guard=lock('gpu'+str(worker))
 ids,counts=source()
 torch.manual_seed(2026)
 model=Chronos2Model.from_pretrained('models/chronos-2',local_files_only=True)
 jobs=[('power',0),('split',0),('reverse',0),('role',2)] if worker==0 else [('full',0),('role',0),('role',1),('role',3)]
 info=[]
 for mode,seed in jobs:
  name=mode+str(seed);path=R/(name+'.npz')
  sig=hashlib.sha256(Path(__file__).read_bytes()+Path(__file__).with_name('base22.py').read_bytes()+ids.tobytes()+raw.tobytes()).hexdigest()
  if path.exists():
   with np.load(path) as old:
    assert old['sig']==sig and np.array_equal(old['ids'],ids)
    info.append([name,*old['audit']])
   continue
  if seed:
   torch.manual_seed(20260+seed);m=Chronos2Model(model.config)
  else:m=model
  m=m.cuda().eval()
  fn=m.encoder._construct_and_invert_group_time_mask
  def infer(w):
   a=make(w,mode=='power')
   n,t,width=a.shape
   def tensor(x):return torch.tensor(x.transpose(0,2,1),device='cuda',dtype=torch.float32).reshape(-1,x.shape[1])
   z=tensor(a[:,:64]);f=tensor(a[:,64:])
   assert torch.isfinite(z).all() and torch.isnan(f.reshape(n,width,-1)[:,-11:]).all()
   g=torch.arange(n,device=z.device).repeat_interleave(width)
   def add(*a,**kw):return modify(fn(*a,**kw),mode,width)
   m.encoder._construct_and_invert_group_time_mask=add
   y=m(context=z,group_ids=g,num_output_patches=(t-64)//16,future_covariates=f).quantile_preds
   v=y[:,list(m.chronos_config.quantiles).index(.5),-16:].mean(1).reshape(n,width)[:,-11:].cpu().numpy()
   v[:,3:]-=v[:,3:].mean(1,keepdims=True)
   assert np.isfinite(v).all()
   return v
  vals=np.full((len(ids),6,11),np.nan);err=0.;leak=0.;cross=0.
  for j in range(1,7):
   ok=counts>=j;w=raw[ids[ok],192:256+j*16]
   v=np.vstack([infer(w[k:k+12]) for k in range(0,len(w),12)])
   vals[ok,j-1]=v
   if j in (2,6):
    err=max(err,float(abs(infer(w[:1])-v[:1]).max()))
    b=w[:3].copy();b[:,64:,4:]+=10.
    leak=max(leak,float(abs(infer(b)-infer(w[:3])).max()))
    if mode not in ('power','full'):
     b=w[:3].copy();b[:,:64,-1]+=1;b[:,:64,-2]-=1
     cross=max(cross,float(abs(infer(b)[:,:3]-infer(w[:3])[:,:3]).max()))
  m.encoder._construct_and_invert_group_time_mask=fn
  audit=[len(ids),counts.sum(),err,leak,cross]
  print(name,audit,flush=True)
  assert err<.01 and leak<1e-6 and cross<.003
  atomic(path,ids=ids,values=vals,sig=sig,audit=audit)
  info.append([name,*audit])
 write('audit'+str(worker),info,'model events blocks batch_error hidden_target local_to_common')
 print('COMPLETE',worker)
if __name__=='__main__':run(int(sys.argv[1]))

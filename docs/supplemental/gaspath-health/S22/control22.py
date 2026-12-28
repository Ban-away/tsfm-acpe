from net22 import torch,Chronos2Model,source

from base22 import *
from net22 import make
@torch.inference_mode()
def run(worker):
 guard=lock('control'+str(worker))
 ids,counts=source()
 torch.manual_seed(2026)
 model=Chronos2Model.from_pretrained('models/chronos-2',local_files_only=True)
 jobs=[('triple',1),('triple',3),('history',0)] if worker==0 else [('triple',2),('weak',0),('speed',0)]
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
   a=make(w,True)
   n,t,width=a.shape
   def tensor(x):return torch.tensor(x.transpose(0,2,1),device='cuda',dtype=torch.float32).reshape(-1,x.shape[1])
   z=tensor(a[:,:64]);f=tensor(a[:,64:])
   assert torch.isfinite(z).all() and torch.isnan(f.reshape(n,width,-1)[:,-11:]).all()
   g=torch.arange(n,device=z.device).repeat_interleave(width)
   def add(*args,**kw):
    mask=fn(*args,**kw)
    prior={'triple':3.,'double':2.,'strong':5.,'weak':1/3}.get(mode,3.)
    val=mask.new_full((len(mask),n),float(np.log(prior)))
    if mode in ('patch','adaptive','opposite'):val[:-((t-64)//16)]=0
    if mode in ('adaptive','opposite'):
     p=w[:,:,1]
     fast=smooth(p,4);slow=smooth(p,16)
     delta=np.abs(fast[:,64:]-slow[:,64:]).reshape(n,-1,16).mean(2)
     ratio=delta/(delta+25.)
     if mode=='opposite':ratio=1-ratio
     val[-ratio.shape[1]:]=torch.as_tensor(np.log(1+4*ratio.T),device=z.device,dtype=mask.dtype)
    if mode=='history':val[-((t-64)//16):]=0
    idx=1 if mode=='speed' else 0
    mask[:,:,:,idx::width]+=val[:,None,None,:]
    return mask
   m.encoder._construct_and_invert_group_time_mask=add
   y=m(context=z,group_ids=g,num_output_patches=(t-64)//16,future_covariates=f).quantile_preds
   v=y[:,list(m.chronos_config.quantiles).index(.5),-16:].mean(1).reshape(n,width)[:,-11:].cpu().numpy()
   v[:,3:]-=v[:,3:].mean(1,keepdims=True)
   assert np.isfinite(v).all()
   return v
  vals=np.full((len(ids),6,11),np.nan);err=0.;leak=0.
  for j in range(1,7):
   ok=counts>=j;w=raw[ids[ok],192:256+j*16]
   v=np.vstack([infer(w[k:k+12]) for k in range(0,len(w),12)])
   vals[ok,j-1]=v
   if j in (2,6):
    err=max(err,float(abs(infer(w[:1])-v[:1]).max()))
    b=w[:3].copy();b[:,64:,4:]+=10.
    leak=max(leak,float(abs(infer(b)-infer(w[:3])).max()))
  m.encoder._construct_and_invert_group_time_mask=fn
  audit=[len(ids),counts.sum(),err,leak]
  print(name,audit,flush=True)
  assert err<.01 and leak<1e-6
  atomic(path,ids=ids,values=vals,sig=sig,audit=audit)
  info.append([name,*audit])
 write('control'+str(worker),info,'model events blocks batch_error hidden_target')
 print('COMPLETE',worker)
if __name__=='__main__':run(int(sys.argv[1]))

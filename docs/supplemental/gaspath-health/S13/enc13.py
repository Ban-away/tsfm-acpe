from phase13 import *
import torch
from chronos.chronos2 import Chronos2Model
torch.set_num_threads(1)
def masked(base,state,mode):
 if mode in ('full','raw','uni'):return base
 # state [windows,8]. Forecast slots use the last observed phase only.
 L=base.shape[0]
 flags=torch.cat([state,state[:,-1:].expand(-1,L-8)],1)
 if mode=='reverse':flags=2-flags
 if mode=='isolated':flags=torch.full_like(flags,2)
 if mode=='self':flags=torch.zeros_like(flags)
 if mode=='terminal':flags=flags[:,-1:].expand_as(flags)
 code=flags.T.repeat_interleave(12,1)[:,:,None]
 idx=torch.arange(base.shape[-1],device=base.device)%12
 query=idx[:,None];key=idx[None,:]
 allow=((query<4)&(key<4))|(query==key)
 allow=allow[None]|((query>=4)&(((code==2)&(key<4))|((code==1)&(key==3))))
 return base.masked_fill(~allow[:,None],torch.finfo(base.dtype).min)
@torch.inference_mode()
def run(worker):
 guard=lock('main'+str(worker))
 a=np.load(R/'panel.npz');w=a['w'][:,:128];x=inputs(w)
 sig=hashlib.sha256(w.tobytes()+Path(__file__).read_bytes()+(D/'phase13.py').read_bytes()).hexdigest()
 m=Chronos2Model.from_pretrained('models/chronos-2',local_files_only=True)
 jobs=[['dynamic','full','self','terminal','random1'],['isolated','raw','uni','reverse','random2']][worker]
 for label in jobs:
  path=R/(label+'.npz')
  if path.exists():
   assert np.load(path)['sig'].item()==sig;continue
  mode=label
  if label.startswith('random'):
   torch.manual_seed(1276+int(label[-1]));m=Chronos2Model(m.config);mode='dynamic'
  m=m.cuda().eval()
  fn=m.encoder._construct_and_invert_group_time_mask
  def pred(z,st):
   n,L,width=z.shape
   v=z-z[:,-8:].mean(1,keepdims=True)
   c=torch.tensor(v.transpose(0,2,1),device='cuda',dtype=torch.float32).reshape(-1,L)
   g=torch.arange(n,device=c.device).repeat_interleave(width)
   if mode=='uni':g=torch.arange(len(c),device=c.device)
   phasecode=torch.tensor(st,device=c.device)
   def custom(*args,**kwargs):return masked(fn(*args,**kwargs),phasecode,mode)
   m.encoder._construct_and_invert_group_time_mask=custom
   y=m(context=c,group_ids=g,num_output_patches=8).quantile_preds
   y=y[:,list(m.chronos_config.quantiles).index(.5),:128].cpu().numpy().reshape(n,width,128).transpose(0,2,1)
   assert np.isfinite(y).all()
   if mode=='raw':return y[:,:,3:]
   b=y[:,:,4:]
   return y[:,:,3:4]+b-b.mean(2,keepdims=True)
  u=np.concatenate([x[:,:,:3],w[:,:,10:]],2) if mode=='raw' else x
  state=phase(x)
  out=np.vstack([pred(u[j:j+8],state[j:j+8]) for j in range(0,len(u),8)])
  err=abs(pred(u[:1],state[:1])-out[:1]).max()
  assert err<.005,err
  if mode not in ('raw','full','uni'):
   z=u[:5].copy();z[:,:,4:]=0
   assert abs(pred(z,state[:5]).mean(2)-out[:5].mean(2)).max()<.001
  m.encoder._construct_and_invert_group_time_mask=fn
  atomic(path,out=out,sig=sig,batch=err)
  print('done',label,len(out),float(err))
if __name__=='__main__':run(int(sys.argv[1]))

from data10 import *
import torch
from chronos.chronos2 import Chronos2Model
torch.set_num_threads(1)
def history(w):
 return np.stack([w[:,:,4]/np.sqrt((w[:,:,6]+273.15)/288.15),1000*w[:,:,5],w[:,:,9],w[:,:,10]],2)
@torch.inference_mode()
def run(rd):
 guard=lock('head'+str(rd))
 f=R/f'native{rd}.npz'
 if f.exists():return
 torch.manual_seed(20261227+rd)
 m=Chronos2Model.from_pretrained('models/chronos-2',local_files_only=True)
 if rd:
  torch.manual_seed(20261227+rd)
  m=Chronos2Model(m.config)
 m=m.cuda().eval()
 ids=view(32)[0]
 y=history(raw[ids,192:256])
 base=y[:,-8:].mean(1,keepdims=True)
 u=(y-base).astype('f')
 def infer(a,group):
  # Forecast only from pre-change history. Trimmed temperature is assessed separately.
  x=torch.tensor(a.transpose(0,2,1),device='cuda').reshape(-1,64)
  g=torch.arange(len(x),device='cuda') if not group else torch.arange(len(a),device='cuda').repeat_interleave(a.shape[2])
  z=m(context=x,group_ids=g,num_output_patches=7).quantile_preds
  assert torch.isfinite(z).all()
  return z[:,list(m.chronos_config.quantiles).index(.5),:97].cpu().numpy().reshape(len(a),a.shape[2],97).transpose(0,2,1)
 out={}
 for group in [False,True]:
  parts=[]
  for j in range(0,len(u),20):
   if group:parts.append(infer(u[j:j+20,:,:3],True))
   else:parts.append(infer(u[j:j+20],False))
  v=np.vstack(parts)
  if group:v=np.concatenate([v,out['uni'][:,:,3:]],2)
  err=abs(infer(u[:1,:,:3] if group else u[:1],group)-v[:1,:,:3 if group else 4]).max()
  assert err<.005,err
  out['group' if group else 'uni']=v
  print(rd,group,len(v),err)
 atomic(f,ids=ids,**out)
if __name__=='__main__':run(int(sys.argv[1]))

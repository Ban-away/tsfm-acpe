from data14 import *
import torch
from chronos.chronos2 import Chronos2Model
torch.set_num_threads(1)
def model():
 return Chronos2Model.from_pretrained('models/chronos-2',local_files_only=True).cuda().eval().requires_grad_(False)
def finish(m,a,loc,scale):
 b=m.encoder.block[-1]
 z=b.layer[1](a.transpose(0,1),attention_mask=a.new_zeros(len(a),1,12,12))[0].transpose(0,1)
 h=m.encoder.final_layer_norm(b.layer[2](z))
 q=m.output_patch_embedding(h).reshape(len(a),12,m.num_quantiles,16)
 v=m.instance_norm.inverse(q[:,:,list(m.chronos_config.quantiles).index(.5)],(loc,scale)).mean(-1)
 return v[:,3:4]+v[:,4:]-v[:,4:].mean(1,keepdims=True)
@torch.no_grad()
def cache(worker):
 guard=lock('cache'+str(worker))
 w=load()[0];x=prepare(w);m=model();buf=[]
 def save(module,args):buf.append(args[0][:,-1].detach().reshape(-1,12,768))
 hook=m.encoder.block[-1].layer[1].register_forward_pre_hook(save)
 old=Path('runs/s13_codex')
 ref=np.vstack([np.load(old/(s+'_full.npz'))['out'] for s in ['cov','bridge']])
 sig=hashlib.sha256(x.tobytes()+Path(__file__).read_bytes()).hexdigest()
 for j in [[1,4,5,8],[2,3,6,7]][worker]:
  path=R/f'end{j}.npz'
  if path.exists():
   assert np.load(path)['sig'].item()==sig;continue
  rows=[];ls=[];ss=[]
  for i in range(0,len(x),10):
   u=x[i:i+10]
   def t(v):return torch.as_tensor(v.transpose(0,2,1),device='cuda',dtype=torch.float32).reshape(-1,v.shape[1])
   z=t(u[:,:128]);v=t(u[:,128:128+j*16])
   g=torch.arange(len(u),device=z.device).repeat_interleave(12)
   out,params,_,_=m.encode(context=z,group_ids=g,num_output_patches=j,future_covariates=v)
   rows.append(buf.pop().cpu());ls.append(params[0].reshape(-1,12,1).cpu());ss.append(params[1].reshape(-1,12,1).cpu())
  hook.remove()
  a,mu,sd=[torch.cat(v).cuda() for v in [rows,ls,ss]]
  r=torch.cat([finish(m,a[i:i+80],mu[i:i+80],sd[i:i+80]) for i in range(0,len(a),80)]).cpu().numpy()
  diff=np.max(abs(r-ref[:,j-1]));print('cached',j,diff)
  assert diff<.002
  atomic(path,a=a.cpu().numpy(),mu=mu.cpu().numpy(),sd=sd.cpu().numpy(),diff=diff,sig=sig)
  hook=m.encoder.block[-1].layer[1].register_forward_pre_hook(save)
if __name__=='__main__':cache(int(sys.argv[1]))

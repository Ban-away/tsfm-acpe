from prefix import *
from torch.nn import functional as F
prior=Path('../verify_4330039')
def build(kind):
 if kind in ('chronos','random'):
  M=Chronos2Pipeline.from_pretrained('../models/amazon/chronos-2',device_map='cpu',local_files_only=True).model
  if kind=='random':
   torch.manual_seed(456);M=type(M)(M.config)
  M=M.cuda().eval()
  for b in M.encoder.block:b.layer[1].forward=MethodType(fast,b.layer[1])
  def call(x):
   gid=torch.arange(len(x),device=x.device).repeat_interleave(4)
   h=M.encode(context=x.flatten(0,1),group_ids=gid,num_output_patches=1)[0].last_hidden_state
   return h[:,:9].reshape(len(x),4,9,-1)
 elif kind=='times':
  from timesfm.timesfm_2p5.timesfm_2p5_torch import TimesFM_2p5_200M_torch_module,util,revin
  M=TimesFM_2p5_200M_torch_module()
  M.load_checkpoint('../models/google/timesfm-2.5-200m-pytorch/model.safetensors')
  M=M.cuda().eval()
  def call(x):
   a=x.reshape(-1,4,32);mask=torch.zeros_like(a,dtype=torch.bool)
   n=mu=sig=a.new_zeros(len(a));means=[];scales=[]
   for i in range(4):
    (n,mu,sig),_=util.update_running_stats(n,mu,sig,a[:,i],mask[:,i])
    means.append(mu);scales.append(sig)
   z=revin(a,torch.stack(means,1),torch.stack(scales,1),reverse=False)
   return M(z,mask)[0][1].reshape(len(x),4,4,-1)
 else:
  from other import build_other
  return build_other(kind)
 return call
@torch.no_grad()
def run(f,kind,call):
 t=time.time();name=f+'.'+kind
 if Path(name+'.features.npy').exists():return
 x,res,sc,tr,va,te=load(f);order=np.load(prior/(f+'.order.npy'))
 assert np.array_equal(order,np.r_[np.random.default_rng(42).choice(tr,3000,replace=False),va,te])
 a=np.load(base/(f+'.npz'))['info']
 assert (a[np.r_[tr,va],3]==1).all() and sum(len(np.unique(a[i,1])) for i in (tr,va,te))==len(np.unique(a[:,1]))
 X=torch.tensor(x[order],device='cuda')
 def enc(x,amp=True):
  with torch.autocast('cuda',dtype=torch.float16,enabled=amp):h=call(x).float()
  return h
 q=enc(X[:16],False);h=enc(X[:16])
 rel=float((h-q).norm()/q.norm());amp=rel<.025
 print(name,'FP16 rel',rel,'amp',amp,'shape',q.shape,flush=True)
 assert torch.isfinite(q).all()
 batch=256
 def get(z):
  y=enc(z,amp)
  if not torch.isfinite(y).all():
   print('fallback',len(z));y=enc(z,False)
  assert torch.isfinite(y).all()
  return y
 z=torch.cat([get(z) for z in X[:3000].split(batch)])
 flat=z.flatten(0,2);mean=flat.mean(0);flat=flat-mean
 _,v=torch.linalg.eigh(flat.T@flat/len(flat));v=v[:,-32:]
 scale=(flat@v).std(0).clamp_min(1e-5)
 torch.save((mean.cpu(),v.cpu(),scale.cpu(),amp),name+'.pca.pt')
 def project(z):return (((z-mean)@v)/scale).clamp(-30,30).half().cpu().numpy()
 out=np.lib.format.open_memmap(name+'.tmp',mode='w+',dtype=np.float16,shape=(len(X),4,z.size(2),32))
 out[:3000]=project(z)
 for i in range(3000,len(X),batch):
  out[i:i+batch]=project(get(X[i:i+batch]))
  if (i-3000)%25600==0:print(name,i,round(time.time()-t,1))
 out.flush();del out
 Path(name+'.tmp').rename(name+'.features.npy')
 print(name,'DONE',round(time.time()-t,1))
if __name__=='__main__':
 k=sys.argv[1];call=build(k)
 for f in sys.argv[2:]:run(f,k,call)

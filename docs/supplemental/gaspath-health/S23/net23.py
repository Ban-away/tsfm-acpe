from data23 import *
from net22 import torch,Chronos2Model,make
def model():
 return Chronos2Model.from_pretrained('models/chronos-2',local_files_only=True).cuda().eval().requires_grad_(False)
@torch.no_grad()
def infer(m,w,mode):
 a=make(w,True);n,t,width=a.shape
 k=(t-64)//16
 if mode=='flat':a[:,64:,0]=0
 def tens(x):return torch.tensor(x.transpose(0,2,1),device='cuda',dtype=torch.float32).reshape(n*width,-1)
 z=tens(a[:,:64]);f=tens(a[:,64:])
 assert torch.isfinite(z).all() and torch.isnan(f.reshape(n,width,-1)[:,1:]).all()
 g=torch.arange(n,device='cuda').repeat_interleave(width)
 fn=m.encoder._construct_and_invert_group_time_mask
 def add(*args,**kw):
  v=fn(*args,**kw)
  if mode=='power':return v
  val=v.new_full((len(v),n),float(np.log(3)))
  if mode=='history':val[-k:]=0
  if mode=='patch':val[:-k]=0
  if mode=='high':val[:-k]=float(np.log(5))
  v[:,:,:,::width]+=val[:,None,None,:]
  return v
 m.encoder._construct_and_invert_group_time_mask=add
 last=[]
 def grab(module,args):last.append(args[0][3::width,-1].detach().cpu().numpy())
 handle=m.encoder.block[-1].layer[2].register_forward_pre_hook(grab)
 try:
  y=m(context=z,group_ids=g,num_output_patches=k,future_covariates=f).quantile_preds
 finally:
  handle.remove()
  m.encoder._construct_and_invert_group_time_mask=fn
 v=y[:,list(m.chronos_config.quantiles).index(.5),-16:].mean(1).reshape(n,width)[:,1:].cpu().numpy()
 v[:,3:]-=v[:,3:].mean(1,keepdims=True)
 assert np.isfinite(v).all() and np.isfinite(last[0]).all()
 return v,last[0]
def previous(a,mode):
 w=a['w'];counts=np.where(a['ok96'],6,2)
 used=np.zeros((len(w),6),bool);v=np.zeros((*used.shape,11))+np.nan
 if mode not in ('flat','high'):
  old=np.load('runs/s22_codex/'+mode+'0.npz')
  _,p,j=np.intersect1d(a['t'],tb.time.values[old['ids']].astype('datetime64[s]').astype(int),return_indices=True)
  for k in range(1,7):
   z=(counts[p]>=k)&np.isfinite(old['values'][j,k-1]).all(1)
   ix=p[z];ij=j[z]
   x=raw[old['ids'][ij],192:256+k*16]
   diff=abs(make(x,True)[:,:64]-make(w[ix,:64+k*16],True)[:,:64])
   eq=(diff.max((1,2))<1e-8)&(abs(x[:,64:,1]-w[ix,64:64+k*16,1]).max(1)<1e-8)
   used[ix[eq],k-1]=True
   v[ix[eq],k-1]=old['values'][ij[eq],k-1]
 return used,v
def run(worker):
 guard=lock('gpu'+str(worker));torch.manual_seed(202623);m=model();a=arrays()
 w=a['w'];counts=np.where(a['ok96'],6,2)
 jobs=[['triple','power','history'],['flat','patch','high']][worker]
 rows=[]
 for mode in jobs:
  out=R/(mode+'.npz');need=mode in ('triple','flat')
  sig=hashlib.sha256(Path(__file__).read_bytes()+w.tobytes()+counts.tobytes()).hexdigest()
  if out.exists():
   with np.load(out) as d:assert d['sig']==sig;rows.append([mode,*d['audit']])
   continue
  used,v=previous(a,mode);hidden=np.zeros((len(w),6,768),np.float32)
  err=leak=prior=same=0.;done=0
  for k in range(1,7):
   idx=np.flatnonzero((counts>=k)&(~used[:,k-1]|need))
   for q in range(0,len(idx),16):
    z=idx[q:q+16];x=w[z,:64+k*16];pred,hidden[z,k-1]=infer(m,x,mode)
    a0=used[z,k-1]
    if a0.any():prior=max(prior,abs(pred[a0]-v[z[a0],k-1]).max())
    v[z,k-1]=pred;done+=len(z)
    if q==0:
     s=x.copy();s[:,64:,4:]+=33
     leak=max(leak,abs(infer(m,s,mode)[0]-pred).max())
     err=max(err,abs(infer(m,x[:1],mode)[0]-pred[:1]).max())
     if mode=='flat':
      s=x.copy();s[:,64:,1]=s[:,56:64,1].mean(1,keepdims=True)
      same=max(same,abs(infer(m,s,'triple')[0]-pred).max())
   print(mode,k,done,'prior diff',prior,flush=True)
  assert np.array_equal(np.isfinite(v).all(2),np.arange(6)<counts[:,None])
  audit=[len(w),counts.sum(),used.sum(),done,err,leak,prior,same]
  print(mode,audit)
  assert max(err,prior,same)<.01 and leak<1e-6
  atomic(out,t=a['t'],sig=sig,values=v,audit=audit,**({'hidden':hidden} if need else {}))
  rows.append([mode,*audit])
 write('audit'+str(worker),rows,'mode events blocks matched inferred batch_error hidden_leak matched_error flat_error')
 print('COMPLETE',worker)
if __name__=='__main__':run(int(sys.argv[1]))

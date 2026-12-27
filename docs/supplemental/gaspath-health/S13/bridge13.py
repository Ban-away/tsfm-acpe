from enc13 import *
def material(v):
 z=v.copy()
 z[:,128:,10:]=0
 a=inputs(z)
 a[:,128:,3:]=np.nan
 return a
@torch.inference_mode()
def run(worker):
 guard=lock('bridge'+str(worker))
 a=np.load('runs/s12_codex/panel.npz')
 b=np.load(R/'panel.npz')
 w=a['w'][(a['fold']==2)&~np.isin(a['g'],b['g'][b['fold']<2])]
 x=material(w)
 sig=hashlib.sha256(x.tobytes()+Path(__file__).read_bytes()+(D/'enc13.py').read_bytes()+(D/'phase13.py').read_bytes()).hexdigest()
 m=Chronos2Model.from_pretrained('models/chronos-2',local_files_only=True).cuda().eval()
 fn=m.encoder._construct_and_invert_group_time_mask
 for label in [['full'],['live']][worker]:
  mode=label.split('_')[-1]
  path=R/('bridge_'+label+'.npz')
  if path.exists():
   assert np.load(path)['sig'].item()==sig;continue
  def pred(z,j):
   n=len(z);step=16*j
   u=z[:,:128]-z[:,120:128].mean(1,keepdims=True)
   c=torch.tensor(u.transpose(0,2,1),device='cuda',dtype=torch.float32).reshape(-1,128)
   g=torch.arange(n,device=c.device).repeat_interleave(12)
   if label.startswith('open'):v=None
   else:
    u2=z[:,128:128+step]-z[:,120:128].mean(1,keepdims=True)
    assert np.isnan(u2[:,:,3:]).all()
    v=torch.tensor(u2.transpose(0,2,1),device=c.device,dtype=c.dtype).reshape(-1,step)
   state=torch.tensor(phase(z[:,:128+step]),device=c.device)
   def custom(*args,**kwargs):
    mask=fn(*args,**kwargs)
    if mode!='live':return masked(mask,state[:,:8],mode)
    flags=torch.cat([state[:,:8],state[:,7:8].expand(-1,len(mask)-8-j),state[:,8:]],1)
    code=flags.T.repeat_interleave(12,1)[:,:,None]
    ix=torch.arange(mask.shape[-1],device=c.device)%12
    a=ix[:,None];b=ix[None,:]
    allow=((a<4)&(b<4))|(a==b)
    allow=allow[None]|((a>=4)&(((code==2)&(b<4))|((code==1)&(b==3))))
    return mask.masked_fill(~allow[:,None],torch.finfo(mask.dtype).min)
   m.encoder._construct_and_invert_group_time_mask=custom
   pred=m(context=c,group_ids=g,num_output_patches=j,future_covariates=v).quantile_preds
   y=pred[:,list(m.chronos_config.quantiles).index(.5),:].reshape(n,12,step)
   assert torch.isfinite(y).all()
   y=y.reshape(n,12,j,16).mean(-1).transpose(1,2).cpu().numpy()
   b=y[:,:,4:]
   return y[:,:,3:4]+b-b.mean(2,keepdims=True)
  def batch(z,j):return np.vstack([pred(z[i:i+10],j) for i in range(0,len(z),10)])
  if label.startswith('open'):
   z=x[len(w)-len(np.load(R/'confirm.npz')['g']):]
   out=batch(z,8);err=abs(out[:1]-pred(z[:1],8)).max()
  else:
   parts=[];err=0.
   for j in range(1,9):
    u=batch(x,j)[:,-1];parts.append(u)
    z=x[:1].copy();z[:,128+j*16:]=np.nan
    err=max(err,abs(u[:1]-pred(z,j)[:,-1]).max())
    print(label,j,len(u),float(err))
   out=np.stack(parts,1)
  assert err<.005
  m.encoder._construct_and_invert_group_time_mask=fn
  atomic(path,out=out,sig=sig,err=err)
  print('complete',label,out.shape)
if __name__=='__main__':run(int(sys.argv[1]))

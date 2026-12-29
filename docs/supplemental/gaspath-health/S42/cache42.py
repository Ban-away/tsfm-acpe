"""Original Chronos-2 through its forecast tokens. Cache layer 12 pre-FFN states, not the labels."""
from base42 import *
from encode21 import net21,torch
def unpack(q):
 return torch.stack([q[...,i:i+6].mean(-1) for i in (0,12,30)],1)
def end42(net,h):
 x=net.encoder.block[-1].layer[2](h)
 return net.encoder.final_layer_norm(x)
def points(net,h,loc,scale):
 v=net.output_patch_embedding(h).reshape(*h.shape[:-1],net.num_quantiles,16)
 u=v[...,net.chronos_config.quantiles.index(.5),:].flatten(-2)
 return net.instance_norm.inverse(u.reshape(-1,48),(loc.reshape(-1,1),scale.reshape(-1,1))).reshape(-1,3,48)
def run(m,x,group=True):
 a=torch.as_tensor(x.transpose(0,2,1).copy(),device='cuda',dtype=torch.float32).reshape(-1,48)
 captured=[]
 def grab(module,inputs):captured.append(inputs[0][:,-3:].reshape(-1,3,3,768).contiguous())
 hook=m.encoder.block[-1].layer[2].register_forward_pre_hook(grab)
 try:
  ids=torch.arange(len(x),device=a.device).repeat_interleave(3) if group else None
  q=m(context=a,group_ids=ids,num_output_patches=3).quantile_preds
 finally:hook.remove()
 _,(loc,scale)=m.instance_norm(a)
 z=captured[0];med=q[:,m.chronos_config.quantiles.index(.5)].reshape(len(x),3,-1)
 return z,loc.reshape(-1,3),scale.reshape(-1,3),med
@torch.inference_mode()
def main(card):
 lock=guard(f'cache{card}')
 key=hashlib.sha256(Path(__file__).read_bytes()+Path(D/'base42.py').read_bytes()).hexdigest()
 dest=R/f'cache{card}.npz'
 if dest.exists():
  assert np.load(dest)['key'].item()==key;return
 assert torch.cuda.device_count()==1 and card in [0,1]
 d=data();X=d['x'];net=net21(card)
 j=np.linspace(0,len(X)-1,13,dtype=int);x=X[j]
 z,u,s,q=run(net,x)
 absmax=lambda x:float(abs(x).max())
 e=absmax(points(net,end42(net,z),u,s)-q)
 alt=x.copy();alt[1:]=alt[1:]*-2.2+3.5
 z1,_,_,q1=run(net,alt)
 e1=absmax(q1[0]-q[0]);e2=absmax(z1[0]-z[0])
 off=np.array([2.,20.,2.])
 z1,_,_,q1=run(net,x+off)
 e3=absmax(q1-q-torch.tensor(off,device=z.device)[None,:,None])
 drop=absmax(z1-z)/(1+absmax(z));print('checks',card,e,e1,e2,e3,drop,flush=True)
 assert max(e,e1,e2)<.0005 and max(e3,drop)<.01
 states=np.empty((len(X),3,3,768),dtype=np.float32)
 aa=np.empty((len(X),3),dtype=np.float32);bb=aa.copy();v=np.empty((len(X),3,3),dtype=np.float32);orig=v.copy()
 for i in range(0,len(X),32):
  r=slice(i,i+32);z,u,s,q=run(net,X[r]);states[r]=z.cpu().numpy()
  aa[r]=u.cpu().numpy();bb[r]=s.cpu().numpy();v[r]=unpack(q).cpu().numpy()
  if not card:orig[r]=unpack(run(net,X[r],False)[-1]).cpu().numpy()
  if i%6400==0:print(i,flush=True)
 assert all(np.isfinite(h).all() for h in [states,aa,bb,v])
 save(f'cache{card}',z=states,loc=aa,scale=bb,median=v,independent=orig if not card else np.empty(0),key=key)
 table(f'checks{card}',[[card,len(v),e,e1,e2,e3,drop,torch.cuda.max_memory_allocated()/1024**2]],'model windows reconstruction isolated_output isolated_state shifted_output shifted_state_scaled peak_mib')
 print('done',flush=True)
if __name__=='__main__':main(int(sys.argv[1]))

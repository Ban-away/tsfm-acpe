"""One frozen pass per backbone. Paired in-block fuel message with forced zero response for flat inputs."""
from sample41 import *
import torch,hashlib
from encode21 import net21
from matched37 import minute
def history():
 a=np.load('runs/s38_codex/sample.npz')
 m,q=minute();t=m.index.values.astype('datetime64[s]').astype(int)
 e=np.load('runs/s26_codex/aligned.npz')['end'];j=np.searchsorted(t,e-60)[:,None]+np.arange(-63,1)
 assert (t[j]==e[:,None]+60*np.arange(-64,0)).all() and m.usable.values[j].all()
 assert (m.segment.values[j]==a['g'][:,None]).all() and np.array_equal(q(155)[j],a['h'][:,:,0])
 return a['h'],q(86)[j]
class Model:
 def __init__(self,card):
  self.net=net21(card);self.p=torch.arange(4,device='cuda')
  self.mask=torch.zeros(1,1,4,4,device='cuda').masked_fill(self.p[None,:]>self.p[:,None],-torch.inf)
  self.g={k:torch.zeros(1,1,k,k,device='cuda') for k in [1,3,4]}
  self.perm=np.random.default_rng(4101).permutation(64)
 def encode(self,h,fuel,small=False):
  B=len(h);m=self.net;t=lambda x:torch.as_tensor(x,device='cuda',dtype=torch.float32)
  def patch(x):
   tm=torch.arange(-64,0,device='cuda').float().expand_as(x)/m.chronos_config.time_encoding_scale
   return m.input_patch_embedding(torch.cat([v.reshape(-1,4,16) for v in (tm,x,torch.ones_like(x))],2))
  def as_tokens(x,n):return x.reshape(-1,B,n,4,768).transpose(2,3)
  def flatten(x):return x.transpose(2,3).reshape(-1,4,768)
  x=t(h-h[:,-1:]).transpose(1,2).reshape(-1,64)
  base=as_tokens(patch(m.instance_norm(x)[0]),3)
  z=torch.asinh(t((fuel-fuel[:,-1:])/20.))
  side=as_tokens(patch(torch.cat([z,torch.zeros_like(z),z[:,self.perm]],0)),1)
  direct=torch.cat([base,side[:1]],3)
  names=['native']
  for j,block in enumerate(m.encoder.block,1):
   time,grp,ff=block.layer
   def temporal(x):
    return as_tokens(time(flatten(x),position_ids=self.p[None].float(),attention_mask=self.mask)[0],x.shape[-2])
   def G(x):
    n=x.shape[-2];w=x.reshape(-1,n,768)
    return grp.self_attention(grp.layer_norm(w),mask=self.g[n])[0].view_as(x)
   def finish(x):return as_tokens(ff(flatten(x)),x.shape[-2])
   v=temporal(base);o=v+G(v)
   u=temporal(direct);direct=finish(u+G(u))
   if j<=6:
    w=temporal(side)
    if j<6:side=finish(w+G(w))
    else:
     msg=G(torch.cat([v.expand(3,-1,-1,-1,-1),w],3))[:,:,:,:3]
     extra=msg[0]-msg[1];wrong=msg[2]-msg[1]
     external=extra[:,-1,0].clone()
     names+=['inside','half','double','shuffle']
     o=torch.cat([o,o+extra,o+.5*extra,o+2*extra,o+wrong])
   base=finish(o)
  norm=m.encoder.final_layer_norm
  out={key:norm(z[:,-1,0]) for key,z in zip(names,base)}
  out['outside']=norm(base[0,:,-1,0]+external)
  out['direct']=norm(direct[0,:,-1,0])
  return {k:w.cpu().numpy() for k,w in out.items()}
@torch.inference_mode()
def main(card):
 assert card in (0,1) and torch.cuda.device_count()==1
 lock=open(R/f'emb{card}.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 dest=R/f'emb{card}.npz'
 sig=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
 if dest.exists():
  assert np.load(dest)['sig'].item()==sig
  return
 h,F=history();old=np.load(f'runs/s21_codex/enc{card}.npz')['b'];m=Model(card)
 print('start',torch.cuda.get_device_name(),card,len(h),flush=True)
 ix=np.linspace(0,len(h)-1,25,dtype=int);x=h[ix];f=F[ix]
 a=m.encode(x,f);b=m.encode(x,np.full_like(f,17.));c=m.encode(x,f+100.);z=m.encode(x[:4],f[:4])
 diff=lambda u,v:float(abs(u-v).max())
 checks=[diff(a['native'],old[ix]),diff(b['inside'],b['native']),max(diff(a[k],c[k]) for k in a),max(diff(a[k][:4],z[k]) for k in a)]
 print('check',checks,flush=True);assert max(checks)<3e-5
 out={k:np.empty((len(h),768),dtype=np.float32) for k in a if k!='native'}
 mx=0.
 for i in range(0,len(h),128):
  sl=slice(i,i+128);p=m.encode(h[sl],F[sl])
  mx=max(mx,diff(p['native'],old[sl]))
  for k in out:out[k][sl]=p[k]
  if i%6400==0:print(i,mx,flush=True)
 assert mx<3e-5 and all(np.isfinite(u).all() for u in out.values())
 tmp=R/f'.emb{card}.npz';np.savez(tmp,**out,sig=sig);tmp.replace(dest)
 save(f'embed{card}',[[card,len(h),*checks,mx,torch.cuda.max_memory_allocated()/1024**2]],'backbone windows native flat offset batch all_native peak_mib')
 print('done',flush=True)
if __name__=='__main__':main(int(sys.argv[1]))

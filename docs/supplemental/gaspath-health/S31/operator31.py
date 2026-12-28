"""Paired midpoint differential group operator within frozen Chronos-2."""
from common31 import *
from encode21 import net21,torch,encode
from torch.nn import functional as F
def view(u,m):
 return u.reshape(len(u),u.shape[1],m.n_heads,m.kv_proj_dim).transpose(1,2)
def out(y,m):return m.o(y.transpose(1,2).reshape(len(y),y.size(2),-1))
def tangent(group,a,b,values_only=False):
 # Inputs are the normalized vectors at this block. Each batch item has its own channel group.
 m=group.self_attention
 mid=(a+b)*.5;dx=a-b
 Q,K,V=[view(v(mid),m) for v in (m.q,m.k,m.v)]
 h=(Q@K.transpose(-1,-2)).softmax(-1)
 z=out(h@V,m)
 v=h@view(m.v(dx),m)
 if not values_only:
  U=view(m.q(dx),m)@K.transpose(-1,-2)+Q@view(m.k(dx),m).transpose(-1,-2)
  v=v+(h*(U-(U*h).sum(-1,True)))@V
 return z,out(v,m)
def represent(net,X,mode,flip=False,base=None,check=False):
 B=len(X);C=3;N=3
 x=torch.as_tensor(X,device='cuda',dtype=torch.float32).transpose(1,2)
 p=torch.zeros_like(x) if base is None else torch.as_tensor(base,device='cuda',dtype=torch.float32).transpose(1,2)
 u=torch.cat([p,x] if flip else [x,p],0).reshape(-1,48)
 if mode=='instance':u=net.instance_norm(u)[0]
 t=torch.arange(-48,0,device='cuda').float().expand_as(u)/net.chronos_config.time_encoding_scale
 h=net.input_patch_embedding(torch.cat([v.reshape(-1,N,16) for v in (t,u,torch.ones_like(u))],2))
 idx=torch.arange(N,device='cuda')
 mask=torch.zeros(1,1,N,N,device='cuda').masked_fill((idx[None,:]>idx[:,None]),-torch.inf)
 gm=torch.zeros(1,1,C,C,device='cuda')
 native=h.clone() if check else None
 inter=[];diff=[]
 for num,layer in enumerate(net.encoder.block,1):
  h=layer.layer[0](h,position_ids=idx[None].float(),attention_mask=mask)[0]
  r=h.reshape(2*B,C,N,-1).transpose(1,2).reshape(2*B*N,C,-1)
  group=layer.layer[1];v=group.layer_norm(r)
  replace=(mode in ('tangent','value') and num in (6,12)) or (mode=='last' and num==12)
  if replace:
   left,right=v.chunk(2)
   z,w=tangent(group,left,right,mode=='value')
   add=torch.cat([z+.5*w,z-.5*w],0)
   if check:
    full=group.self_attention(v,mask=gm)[0]
    diff.append(float((add-full).norm()/full.norm().clamp(min=1.e-9)))
  else:add=group.self_attention(v,mask=gm)[0]
  h=layer.layer[2]((r+add).reshape(2*B,N,C,-1).transpose(1,2).reshape(2*B*C,N,-1))
  if num in (6,12):
   y=net.encoder.final_layer_norm(h).reshape(2,B,C,N,-1)
   # Equal averaging over the three condition channels, plus the terminal power state.
   u=y[0]-y[1];inter.append(torch.cat([u.mean((1,2)),u[:,0,-1]],1))
 if check and mode=='plain':
  ids=torch.arange(2*B,device='cuda').repeat_interleave(C)
  m=net.encoder._construct_and_invert_group_time_mask(ids,torch.ones(2*B*C,N,device='cuda'),native.dtype)
  for layer in net.encoder.block:
   native=layer(native,position_ids=idx[None].float(),attention_mask=mask,group_time_mask=m)[0]
  diff=[float(abs(h-native).max())]
 return torch.cat(inter,1),diff
def audit(net,X):
 x=X[:8]
 normal,c=represent(net,x,'plain',check=True)
 assert c[0]<.0002,c
 v,m=represent(net,x,'tangent',check=True)
 back,_=represent(net,x,'tangent',flip=True)
 zero,_=represent(net,x,'tangent',base=x)
 solo,_=represent(net,x[:1],'tangent')
 a=float(abs(v+back).max());b=float(abs(zero).max());s=float(abs(v[:1]-solo).max())
 assert max(a,b,s)<.00025,(a,b,s)
 # Compare analytic derivative to independent autograd on the native affine projections and softmax.
 q=net.encoder.block[5].layer[1]
 torch.manual_seed(7201)
 with torch.enable_grad():
  u=q.layer_norm(torch.randn(16,3,768,device='cuda'))
  z=q.layer_norm(torch.randn_like(u))
  mid=(u+z)/2;dx=u-z
  def fun(y):
   m=q.self_attention
   Q,K,V=[view(k(y),m) for k in (m.q,m.k,m.v)]
   return out((Q@K.transpose(-1,-2)).softmax(-1)@V,m)
  y,t=torch.autograd.functional.jvp(fun,mid,dx)
  ref,der=tangent(q,u,z);error=float((der-t).norm()/t.norm())
  assert error<1.e-5
 return [c[0],a,b,s,error,*m]
def main(worker):
 job=lock('model'+str(worker));d=load();X=d['X']
 tasks=[('tangent',0),('plain',0),('value',0),('last',0),('instance',0),('rand1',1),('rand2',2),('rand3',3)]
 cache=[];rd0=-1
 for name,rd in tasks[worker::2]:
  target=R/(name+'.npz');key=sig(__file__,R/'daily.npz',D/'principle.md',D/'protocol.md',Path('models/chronos-2/config.json'))+name
  if target.exists():
   u=np.load(target);assert str(u['key'])==key
   cache.append([name,len(X),*u['test']]);continue
  if rd!=rd0:
   if rd0>=0:del net
   net=net21(rd);rd0=rd
   with torch.no_grad():test=audit(net,X)
  with torch.no_grad():
   mode='tangent' if rd else name
   F=np.vstack([represent(net,X[t:t+96],mode)[0].cpu().numpy() for t in range(0,len(X),96)])
  assert np.isfinite(F).all() and F.shape==(len(X),3072)
  save(name,key=key,features=F,test=test)
  cache.append([name,len(X),*test]);print(name,test,flush=True)
 write('gpu'+str(worker),cache,'method windows native_error swap_error self_error isolation_error jvp_relative altered6 altered12')
 print('COMPLETE',worker)
if __name__=='__main__':main(int(sys.argv[1]))

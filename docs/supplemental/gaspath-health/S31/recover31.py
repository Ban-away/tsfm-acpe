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
 B=len(X);C=3;N=4
 x=torch.as_tensor(X,device='cuda',dtype=torch.float32).transpose(1,2)
 p=torch.zeros_like(x) if base is None else torch.as_tensor(base,device='cuda',dtype=torch.float32).transpose(1,2)
 u=torch.cat([p,x] if flip else [x,p],0).reshape(-1,64)
 if mode=='instance':u=net.instance_norm(u)[0]
 t=torch.arange(-64,0,device='cuda').float().expand_as(u)/net.chronos_config.time_encoding_scale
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
  replace=mode=='every' or (mode in ('tangent','value') and num in (6,12)) or (mode=='last' and num==12)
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
def main(worker):
 guard=lock('recovery'+str(worker));d=dict(np.load(R/'short.npz'));cache=[];rd0=-1
 x=d['X'][:,:,:3]
 for name in ['plain','tangent','value','every','reverse','random1','random2','random3'][worker::2]:
  target=R/('rec_'+name+'.npz');key=sig(__file__,R/'short.npz',D/'recovery.md')+name
  if target.exists():
   u=np.load(target);assert str(u['key'])==key
   cache.append([name,len(x),*u['test']]);continue
  rd=int(name[-1]) if name.startswith('random') else 0
  if rd!=rd0:
   if rd0>=0:del net
   net=net21(rd);rd0=rd
  mode='tangent' if rd or name=='reverse' else name
  X=x[:,::-1].copy() if name=='reverse' else x
  flat=np.broadcast_to(X.mean(1,keepdims=True),X.shape).copy()
  with torch.no_grad():
   a=X[:6];b=flat[:6]
   val,m=represent(net,a,mode,base=b,check=True)
   same,_=represent(net,b,mode,base=b)
   other,_=represent(net,a,mode,base=b,flip=True)
   single,_=represent(net,a[:1],mode,base=b[:1])
   test=[float(same.abs().max()),float((val+other).abs().max()),float((single-val[:1]).abs().max())]
   assert max(test)<.00025,test
   F=np.vstack([represent(net,X[t:t+96],mode,base=flat[t:t+96])[0].cpu().numpy() for t in range(0,len(X),96)])
  assert np.isfinite(F).all() and F.shape==(len(X),3072)
  save('rec_'+name,key=key,features=F,test=test)
  cache.append([name,len(X),*test]);print(name,test,flush=True)
 write('rec_gpu'+str(worker),cache,'method windows constant_error swap_error isolation_error')
 print('COMPLETE',worker)
if __name__=='__main__':main(int(sys.argv[1]))

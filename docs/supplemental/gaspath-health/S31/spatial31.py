"""Remove common temperature before encoding. Separate shared and local group updates."""
from common31 import *
from encode21 import net21,torch
def center(h):return h-h.mean(1,keepdim=True)
def addgroup(g,r):
 return g.self_attention(g.layer_norm(r),mask=torch.zeros(1,1,r.size(1),r.size(1),device=r.device))[0]
def modify(g,r):
 # Spatial mean here is a hidden vector. This is not an estimate of outlet mean temperature.
 profile=r[:,5:];pc=profile.mean(1,keepdim=True)
 shared=addgroup(g,torch.cat([r[:,:5],pc],1))
 loc=center(addgroup(g,center(profile)))
 return torch.cat([shared[:,:5],shared[:,5:]+loc],1)
@torch.no_grad()
def embed(m,X,mode,verify=False):
 width={'load':3,'mechanical':5}.get(mode,13)
 B=len(X);C=width;N=4
 x=torch.as_tensor(X[:,:,:width],dtype=torch.float32,device='cuda').transpose(1,2).reshape(-1,64)
 t=torch.arange(-64,0,device='cuda').float().expand_as(x)/m.chronos_config.time_encoding_scale
 h=m.input_patch_embedding(torch.cat([v.reshape(-1,N,16) for v in (t,x,torch.ones_like(x))],2))
 idx=torch.arange(N,device='cuda')
 mask=torch.zeros(1,1,N,N,device='cuda').masked_fill((idx[None,:]>idx[:,None]),-torch.inf)
 orig=h.clone() if verify else None
 inter=[];err=[]
 for num,layer in enumerate(m.encoder.block,1):
  h=layer.layer[0](h,position_ids=idx[None].float(),attention_mask=mask)[0]
  r=h.reshape(B,C,N,-1).transpose(1,2).reshape(B*N,C,-1)
  g=layer.layer[1]
  split=mode=='split' or (mode=='late' and num>=7)
  add=modify(g,r) if split else addgroup(g,r)
  if verify and split:
   common=addgroup(g,torch.cat([r[:,:5],r[:,5:].mean(1,keepdim=True)],1))
   err.append(float((common[:,5]-add[:,5:].mean(1)).abs().max()))
  h=layer.layer[2]((r+add).reshape(B,N,C,-1).transpose(1,2).reshape(B*C,N,-1))
  if num in (6,12):
   y=m.encoder.final_layer_norm(h).reshape(B,C,N,-1).mean(2)
   # Controls use the same readout size. A single vector for the whole exhaust family.
   other=[y[:,:3].mean(1)]
   if C>3:other.append(y[:,3:5].mean(1))
   if C>5:other.append(y[:,5:].mean(1))
   inter.append(torch.cat([torch.stack(other).mean(0),y[:,0]],1))
 if verify and mode=='all':
  ids=torch.arange(B,device='cuda').repeat_interleave(C)
  M=m.encoder._construct_and_invert_group_time_mask(ids,torch.ones(B*C,N,device='cuda'),orig.dtype)
  for layer in m.encoder.block:
   orig=layer(orig,position_ids=idx[None].float(),attention_mask=mask,group_time_mask=M)[0]
  err.append(float(abs(h-orig).max()))
 return torch.cat(inter,1),max(err,default=0.)
def audit(m,d,mode):
 x=d['X'][:7];u,test=embed(m,x,mode,True)
 b=x.copy();b[:,:,[5,6]]=x[:,:,[6,5]]
 change=float(abs(embed(m,b,mode)[0]-u).max())
 single=float(abs(embed(m,x[:1],mode)[0]-u[:1]).max())
 v=x*d['sd']+d['mu'];z=v[:,:,5:]+np.linspace(300.,302.,64)[None,:,None]
 v[:,:,5:]=z-z.mean(2,keepdims=True)
 err=float(abs(embed(m,(v-d['mu'])/d['sd'],mode)[0]-u).max())
 assert max(test,change,single,err)<.00025,(test,change,single,err)
 return [test,change,single,err]
def main(worker):
 guard=lock('spatial'+str(worker));d=dict(np.load(R/'short.npz'));cache=[];rd0=-1
 for name in ['load','mechanical','all','late','split','random1','random2','random3'][worker::2]:
  target=R/('sp_'+name+'.npz');key=sig(__file__,R/'short.npz',D/'followup.md')+name
  if target.exists():
   u=np.load(target);assert str(u['key'])==key
   cache.append([name,len(d['X']),*u['test']]);continue
  rd=int(name[-1]) if name.startswith('random') else 0
  if rd!=rd0:
   if rd0>=0:del net
   net=net21(rd);rd0=rd
  mode='split' if rd else name
  test=audit(net,d,mode)
  F=np.vstack([embed(net,d['X'][t:t+64],mode)[0].cpu().numpy() for t in range(0,len(d['X']),64)])
  assert np.isfinite(F).all() and F.shape==(len(d['X']),3072)
  save('sp_'+name,key=key,features=F,test=test)
  cache.append([name,len(F),*test]);print(name,test,flush=True)
 write('space_gpu'+str(worker),cache,'method windows native_or_group_error permutation_error isolation_error common_shift_error')
 print('COMPLETE',worker)
if __name__=='__main__':main(int(sys.argv[1]))

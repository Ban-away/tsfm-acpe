"""Paired Chronos-2 paths. A block from the slow stream spans five blocks in the fast stream."""
from common46 import *
from encode21 import torch,net21
import time
def paired(m):
 assert len(m.encoder.block)==12 and m.chronos_config.use_reg_token
 med=list(m.chronos_config.quantiles).index(.5);assert med==10
 device='cuda'
 zeros=lambda *sh:torch.zeros(*sh,device=device)
 gt={k:zeros(1,1,k,k) for k in [3,6]}
 tm={k:(torch.arange(k,device=device)[None].float(),zeros(1,1,1,k)) for k in [51,11]}
 def encode(x,k):
  a,_,ls=m._prepare_patched_context(x,None)
  f=m._prepare_patched_future(None,None,ls,k,len(x))[0]
  reg=m.shared(torch.full((len(x),1),m.config.reg_token_id,dtype=torch.long,device=device))
  z=torch.cat([m.input_patch_embedding(a),reg,m.input_patch_embedding(f)],1)
  return z,ls
 def decode(h,ls,k):
  n=len(h)//2
  h=m.encoder.final_layer_norm(h[:,-k:])
  u=m.output_patch_embedding(h).reshape(-1,k,21,16)[:,:,med].reshape(-1,k*16)
  y=m.instance_norm.inverse(u,tuple(torch.cat([v,v]) for v in ls))
  if k==6:y=y.repeat_interleave(5,dim=1)
  return y.reshape(2,n//3,3,30,16).mean(-1).permute(0,1,3,2).contiguous()
 def att(a,z):
  v=z.shape[2]
  return a.self_attention(z.reshape(-1,v,z.shape[-1]),mask=gt[v])[0].reshape_as(z)
 def pool(z):
  # [batch,51,3,768] -> [batch,11,3,768], with the register kept separate
  y=torch.cat([z[:,:20],z[:,21:]],1).unflatten(1,(10,5)).mean(2)
  return torch.cat([y[:,:4],z[:,20:21],y[:,4:]],1)
 def expand(z):
  return torch.cat([z[:,:4].repeat_interleave(5,1),z[:,4:5],z[:,5:].repeat_interleave(5,1)],1)
 def forward(raw,verify=False):
  b=len(raw)
  x=torch.as_tensor(raw,device=device,dtype=torch.float32).transpose(1,2).reshape(-1,320)
  xs=x.reshape(len(x),64,5).mean(-1)
  h=[];ls=[]
  for a,k in [(x,30),(xs,6)]:
   z,v=encode(a,k);ls.append(v);h.append(torch.cat([z,z]))
  error=zeros(1)
  for l,layer in enumerate(m.encoder.block):
   t,a,ff=layer.layer
   before=[];norm=[]
   for w in h:
    p,mask=tm[w.shape[1]]
    u=t(w,position_ids=p,attention_mask=mask)[0]
    before.append(u)
    norm.append(a.layer_norm(u).reshape(b*2,3,w.shape[1],-1).transpose(1,2))
   f,s=norm
   ff0,ff1=att(a,f).chunk(2)
   ss0=att(a,s[:b])
   shared=att(a,torch.cat([pool(f[b:]),s[b:]],2))
   low,ss1=shared.chunk(2,2)
   mixed=ff1+expand(low-pool(ff1))
   if verify:error=torch.maximum(error,abs(pool(mixed)-low).amax())
   h=[]
   for u,v in zip(before,[torch.cat([ff0,mixed]),torch.cat([ss0,ss1])]):
    h.append(ff(u+v.transpose(1,2).reshape_as(u)))
  out=[decode(w,v,k) for w,v,k in zip(h,ls,[30,6])]
  F=torch.stack(out)
  if verify:
   for j,(ctx,k) in enumerate([(x,30),(xs,6)]):
    a=m(context=ctx,group_ids=torch.arange(b,device=device).repeat_interleave(3),num_output_patches=k)
    y=a.quantile_preds[:,med].repeat_interleave(30//k,dim=1).reshape(b,3,30,16).mean(-1).transpose(1,2)
    error=torch.maximum(error,abs(y-F[j,0]).amax())
   return F.cpu().numpy(),error.item()
  return F.cpu().numpy()
 return forward
@torch.inference_mode()
def main(card):
 assert card in [0,1]
 key='net'+str(card);lk=lock(key)
 if (R/(key+'.npz')).exists():raise RuntimeError('existing inference')
 d=data();m=net21(card)
 f=paired(m)
 def prepare(x):return x[:,:320,1:]-d['driver'][:,:320]
 x=prepare(d['x']);sel=np.arange(len(x))[::5000]
 y,err=f(x[sel],True)
 solo=abs(f(x[sel[:1]])-y[:,:,:1]).max()
 d['x'][sel,320:,1:]=1.e5
 leak=abs(f(prepare(d['x'])[sel])-y).max()
 diff=abs(y[:,0]-y[:,1]).max()
 assert max(err,solo,leak)<.003 and diff>0,(err,solo,leak,diff)
 print('checked',card,err,solo,leak,diff,flush=True)
 tic=time.monotonic();z=np.empty((2,2,len(x),30,3),'f')
 for i in range(0,len(x),48):
  block=f(x[i:i+48]);z[:,:,i:i+block.shape[2]]=block
  if i%2400==0:print(i,len(x),time.monotonic()-tic,flush=True)
 assert np.isfinite(z).all()
 save(key,val=z,signature=sig(__file__,D/'design.md'))
 write('core'+str(card),[[card,len(x),len(sel),err,solo,leak,diff]],'backbone windows checks native_or_mean_error batch_error mask_error change')
 print('finished',card,time.monotonic()-tic)
if __name__=='__main__':main(int(sys.argv[1]))

"""Exact group-local pass to the input of the last FF. Store the response tokens only."""
from common44 import *
from encode21 import torch,net21
import time
def capture(m):
 t=lambda a:torch.as_tensor(a,device='cuda',dtype=torch.float32)
 assert len(m.encoder.block)==12 and m.chronos_config.use_reg_token
 med=list(m.chronos_config.quantiles).index(.5);assert med==10
 times=t(np.arange(27)[None]);mask=t(np.zeros((1,1,1,27)));gm=t(np.zeros((1,1,4,4)))
 def encode(a):
  x=a[:,:,:320].reshape(-1,320);f=a[:,:,320:].reshape(-1,96).clone()
  f.view(len(a),4,96)[:,1:]=torch.nan
  p,_,ls=m._prepare_patched_context(x,None)
  ft=m._prepare_patched_future(f,None,ls,6,len(x))[0]
  reg=m.shared(torch.full((len(x),1),m.config.reg_token_id,dtype=torch.long,device='cuda'))
  z=torch.cat([m.input_patch_embedding(p),reg,m.input_patch_embedding(ft)],1)
  return z.reshape(len(a),4,27,-1),ls,x,f
 def read(z,x,check=False):
  n=len(z);h=z
  for j in range(12):
   op=m.encoder.block[j].layer
   b=op[0](h.reshape(n*4,27,-1),position_ids=times,attention_mask=mask)[0]
   a=op[1]
   u=a.layer_norm(b).reshape(n,4,27,-1).transpose(1,2).reshape(n*27,4,-1)
   v=a.self_attention(u,mask=gm)[0].reshape(n,27,4,-1).transpose(1,2)
   h=b.reshape(n,4,27,-1)+v
   if j<11:h=op[2](h)
  return h[:,1:,21:].transpose(1,2).contiguous()
 def run(x):
  z,ls,cov,future=encode(t(x).transpose(1,2))
  h=read(z,x)
  f=m.encoder.final_layer_norm(m.encoder.block[-1].layer[2](h.transpose(1,2).reshape(len(h)*3,6,-1)))
  y=m.output_patch_embedding(f).reshape(-1,6,21,16)[:,:,med].reshape(-1,96)
  u=tuple(a.reshape(len(h),4,-1)[:,1:].reshape(3*len(h),-1) for a in ls)
  pred=m.instance_norm.inverse(y,u).reshape(len(h),3,6,16).mean(-1)
  return h,pred
 return run
@torch.no_grad()
def main(card):
 h=lock('cache'+str(card));target=R/f'pre{card}.npy'
 assert not target.exists()
 d=data();m=net21(card);run=capture(m)
 ref=np.load(f'runs/s36_codex/net{card}.npz')['native']
 ix=d['first'];x=d['x'][ix];idx=[0,500,1000,10000]
 a=x[idx].copy()
 base,pred=run(a);single=run(a[:1])[0]
 a[:,320:,1:]=777
 change=run(a)[0]
 leak=(base-change).abs().max().item();iso=(single-base[:1]).abs().max().item()
 err=abs(pred.cpu().numpy()-ref[ix[idx]]).max()
 print('mask isolation reference',leak,iso,err)
 assert leak==0 and max(iso,err)<.003
 z=np.lib.format.open_memmap(R/f'pre{card}.part',mode='w+',dtype='float32',shape=(len(x),6,3,768))
 tic=time.time();err=0
 for i in range(0,len(x),96):
  v,u=run(x[i:i+96])
  z[i:i+len(u)]=v.cpu().numpy()
  err=max(err,abs(u.cpu().numpy()-ref[ix[i:i+len(u)]]).max())
  if i%4800==0: print(i,len(x),err,time.time()-tic)
 assert err<.004 and np.isfinite(z).all()
 z.flush();del z
 (R/f'pre{card}.part').replace(target)
 write(f'cache{card}',[[card,len(x),leak,iso,err]],'random windows leak isolation native_error')
 print('done',card)
if __name__=='__main__':main(int(sys.argv[1]))

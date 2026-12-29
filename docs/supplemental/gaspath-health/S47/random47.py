"""Two new frozen random initializations of the original parallel paths. Reuse seed 42 from S46."""
from common47 import *
from encode21 import torch,net21
from base21 import seeds as original_seeds
import time
@torch.inference_mode()
def main(card):
 assert_ready();index=card+2;seed=seeds[index-1];assert original_seeds==seeds
 key='rand'+str(seed);lk=lock(key)
 if (R/(key+'.npz')).exists():return
 m=net21(index);med=list(m.chronos_config.quantiles).index(.5);assert med==10
 tm={n:torch.arange(n,device='cuda')[None].float() for n in [51,11]}
 tg=torch.zeros(1,1,3,3,device='cuda')
 def execute(x,k,test=False):
  a,_,ls=m._prepare_patched_context(x,None)
  f=m._prepare_patched_future(None,None,ls,k,len(x))[0]
  z=m.shared(torch.full((len(x),1),m.config.reg_token_id,dtype=torch.long,device='cuda'))
  h=torch.cat([m.input_patch_embedding(a),z,m.input_patch_embedding(f)],1)
  n,l,dim=h.shape;mask=torch.zeros(1,1,1,l,device='cuda')
  for block in m.encoder.block:
   op,ga,ff=block.layer
   b=op(h,position_ids=tm[l],attention_mask=mask)[0]
   u=ga.layer_norm(b).reshape(n//3,3,l,dim).transpose(1,2).reshape(-1,3,dim)
   v=ga.self_attention(u,mask=tg)[0].reshape(n//3,l,3,dim).transpose(1,2)
   h=ff(b+v.reshape_as(b))
  y=m.output_patch_embedding(m.encoder.final_layer_norm(h[:,-k:])).reshape(-1,k,21,16)[:,:,med].reshape(-1,k*16)
  p=m.instance_norm.inverse(y,ls)
  if test:
   ref=m(context=x,group_ids=torch.arange(n//3,device='cuda').repeat_interleave(3),num_output_patches=k)
   assert torch.allclose(p,ref.quantile_preds[:,med],atol=.001,rtol=1.e-4)
  return p.repeat_interleave(30//k,dim=1).reshape(n//3,3,30,16).mean(-1).transpose(1,2)
 def predict(u,test=False):
  x=torch.as_tensor(u,device='cuda').transpose(1,2).reshape(-1,320)
  return torch.stack([execute(x,30,test),execute(x.reshape(-1,64,5).mean(2),6,test)]).cpu().numpy()
 out={};rows=[];tic=time.monotonic()
 for phase in ('original','other'):
  d=sample(phase);past=d['x'][:,:320,1:]-d['driver'][:,:320]
  j=np.arange(0,len(past),5000)
  v=predict(past[j],True);batch=abs(predict(past[:1])-v[:,:1]).max()
  assert batch<.003
  y=np.empty((2,len(past),30,3),'f')
  for i in range(0,len(past),96):
   val=predict(past[i:i+96]);y[:,i:i+val.shape[1]]=val
   if i%4800==0:print(seed,phase,i,len(past),round(time.monotonic()-tic),flush=True)
  assert np.isfinite(y).all() and np.max(abs(y[:,j]-v))<.003
  out[phase]=y;rows.append([seed,phase,len(past),len(j),batch])
 save(key,**out)
 write(key,rows,'seed sample windows checks batch_error')
 print('done',seed,round(time.monotonic()-tic))
if __name__=='__main__':main(int(sys.argv[1]))

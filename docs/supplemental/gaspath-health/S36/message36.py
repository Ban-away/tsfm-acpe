"""Paired hold/real forward paths with thermal state transport inside Chronos-2."""
from common36 import *
from encode21 import torch,net21
import time
def kernel(tau,reverse=False):
 r=np.exp(-16/tau);i=np.arange(6)
 b=np.tril((1-r)*r**(i[:,None]-i))
 if reverse:
  for j in i:b[j,:j+1]=b[j,:j+1][::-1].copy()
 assert np.allclose(b.sum(1),1-r**(i+1))
 return b
@torch.inference_mode()
def run(card):
 guard=lock('message'+str(card));file=R/f'message{card}.npz'
 key=sig(__file__,R/'bench.npz',D/'message.md')
 if file.exists():
  assert str(np.load(file)['signature'])==key
  print('existing');return
 d=data();m=net21(card)
 t=lambda a:torch.as_tensor(a,device='cuda',dtype=torch.float32)
 assert len(m.encoder.block)==12 and m.chronos_config.use_reg_token
 med=list(m.chronos_config.quantiles).index(.5);assert med==10
 times=t(np.arange(27)[None]);mask=t(np.zeros((1,1,1,27)))
 gm=t(np.zeros((1,1,4,4)))
 params={'m16':t(kernel(16))}
 if card==0:params.update(m32=t(kernel(32)))
 def encode(a):
  x=a[:,:,:320].reshape(-1,320);f=a[:,:,320:].reshape(-1,96).clone()
  f.view(len(a),4,96)[:,1:]=torch.nan
  p,_,ls=m._prepare_patched_context(x,None)
  ft=m._prepare_patched_future(f,None,ls,6,len(x))[0]
  reg=m.shared(torch.full((len(x),1),m.config.reg_token_id,dtype=torch.long,device='cuda'))
  z=torch.cat([m.input_patch_embedding(p),reg,m.input_patch_embedding(ft)],1)
  return z.reshape(len(a),4,27,-1),ls,x,f
 def stage(z,keys):
  n=len(z);dim=z.shape[-1];k=len(keys)
  z=z.reshape(k+1,n//(k+1),4,27,dim);b=z.shape[1]
  for j in range(12):
   op=m.encoder.block[j].layer
   z=op[0](z.reshape(-1,27,dim),position_ids=times,attention_mask=mask)[0]
   a=op[1]
   u=a.layer_norm(z).reshape(n,4,27,dim).transpose(1,2).reshape(-1,4,dim)
   v=a.self_attention(u,mask=gm)[0].reshape(n,27,4,dim).transpose(1,2).contiguous().view(k+1,b,4,27,dim)
   base=v[0,:,3,21:]
   for j2,key2 in enumerate(keys,1):
    if key2!='native':
     delta=v[j2,:,3,21:]-base
     v[j2,:,3,21:]=base+params[key2]@delta
   z=op[2](z+v.view(-1,27,dim))
  return z.reshape(n,4,27,dim)
 def read(z,ls):
  h=m.encoder.final_layer_norm(z[:,:,21:].reshape(-1,6,z.shape[-1]))
  y=m.output_patch_embedding(h).reshape(-1,6,21,16)[:,:,med].reshape(-1,96)
  return m.instance_norm.inverse(y,ls).reshape(-1,4,6,16).mean(-1)[:,1:]
 def operate(x,check=False):
  f=t(x).transpose(1,2);a=f.clone();a[:,0,320:]=0
  z,ls,cov,future=encode(torch.cat([a,f]))
  n=len(a)
  keys=list(params)
  if check:keys.append('native')
  m0=len(keys)
  dup=lambda y:torch.cat([y]+[y[len(y)//2:]]*(m0-1))
  out=read(stage(dup(z),keys),tuple(dup(v) for v in ls))
  answer=dict(zip(['hold']+keys,out.chunk(1+m0)))
  if check:
   q=m(context=cov,group_ids=torch.arange(2*n,device='cuda').repeat_interleave(4),future_covariates=future,num_output_patches=6)
   gold=q.quantile_preds[:,med].reshape(-1,4,6,16).mean(-1)[:,1:]
   out=torch.cat([answer['hold'],answer['native']]);err=(out-gold).abs().max().item()
   assert torch.allclose(out,gold,atol=.002,rtol=.0002),err
   return err
  return {k:v.cpu().numpy() for k,v in answer.items()}
 x=d['x'][d['first']];assert (x[:,320:,1:]==0).all()
 v=x[[0,120,700,4000,8000]].copy()
 a=operate(v);native=operate(v,True);solo=operate(v[:1])
 isolated=max(float(abs(a[k][0]-solo[k][0]).max()) for k in a)
 v[:,320:,1:]=9000
 changed=operate(v)
 leak=max(float(abs(a[k]-changed[k]).max()) for k in a)
 v[:,320:,0]=0
 zero=operate(v)
 check=max(float(abs(zero[k]-zero['hold']).max()) for k in a)
 print('checks',native,isolated,leak,check,flush=True)
 assert max(isolated,leak,check)<.002
 start=time.time();result={k:np.empty((len(x),3,6),'f') for k in a}
 for i in range(0,len(x),64):
  values=operate(x[i:i+64])
  for k,b in values.items():result[k][i:i+64]=b
  if i%3200==0 or i==320:print(i,len(x),time.time()-start,flush=True)
 assert all(np.isfinite(v).all() for v in result.values())
 prev=np.load(R/f'net{card}.npz')
 olderr=abs(result['hold']-prev['hold'][d['first']]).max()
 assert olderr<.002,olderr
 diff=np.mean(abs(result['m16']-prev['native'][d['first']]),axis=(0,2))
 assert diff[2]>0
 save('message'+str(card),signature=key,**{k:v[d['inv']] for k,v in result.items()})
 write('message'+str(card),[[card,len(x),native,isolated,leak,check,olderr,*diff]],'random unique native_error isolation leakage zero reference_error speed pressure temperature')
 print('complete',time.time()-start)
if __name__=='__main__':run(int(sys.argv[1]))

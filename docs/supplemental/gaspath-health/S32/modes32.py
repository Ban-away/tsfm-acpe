from memory32 import paths
from base32 import *
from encode21 import net21,torch
@torch.inference_mode()
def main(card):
 hold=lock('modes'+str(card));d=data();m=net21(card)
 key=sig(D/'modes32_initial.py',R/'input.npz',D/'modes.md',D/'memory32.py')
 path=R/f'modes{card}.npz'
 if path.exists():
  assert str(np.load(path)['signature'])==key;return
 x=paths(d)[0][:,::2].copy()
 q=list(m.chronos_config.quantiles).index(.5);width=x.shape[1];assert width==5
 original=np.load(R/f'thermal{card}.npz')['delta'][:,::2]
 logs=[];out={};checks=[]
 def call(x):
  a=torch.as_tensor(x,device='cuda',dtype=torch.float32).reshape(-1,64)
  ids=torch.arange(len(a),device=a.device)
  y=m(context=a,group_ids=ids,num_output_patches=6).quantile_preds
  return y[:,q,-16:].mean(1).reshape(len(x),width).cpu().numpy()
 error=abs(call(x[:16])-original[:16]).max()
 assert error<.001,error
 for mode in ['group','shared','contrast']:
  def hook(layer,args,output):
   v=args[0];b,t,e=v.shape
   f=lambda a:a.reshape(-1,width,t,e).transpose(1,2).reshape(-1,width,e)
   u=f(v);solo=f(output.hidden_states)
   mixed=u+layer.self_attention(layer.layer_norm(u),mask=v.new_zeros(1,1,width,width))[0]
   delta=mixed-solo;mean=delta.mean(1,keepdim=True)
   h={'group':mixed,'shared':solo+mean,'contrast':mixed-mean}[mode]
   if verify:checks.append(float((h.mean(1)-(solo if mode=='contrast' else mixed).mean(1)).abs().max()))
   output.hidden_states=h.reshape(-1,t,width,e).transpose(1,2).reshape(b,t,e)
   return output
  handles=[m.encoder.block[k].layer[1].register_forward_hook(hook) for k in (5,11)]
  verify=True
  z=call(x[:8]);iso=abs(z[0]-call(x[:1])[0]).max()
  assert max(checks)<.001 and iso<.001
  verify=False
  y=np.empty_like(original)
  part=R/f'partial{card}{mode}.npz'
  if part.exists():
   cache=np.load(part);assert str(cache['signature'])==key
   y=cache['y'];assert np.max(abs(y[:8]-z))<.001
  for i in range(0,0 if part.exists() else len(x),24):
   y[i:i+24]=call(x[i:i+24])
   if i%12000==0:print(mode,i,flush=True)
  for h in handles:h.remove()
  change=abs(y-original).mean()
  assert np.isfinite(y).all()
  print('mean absolute change',mode,change,flush=True)
  logs.append([card,mode,len(y),error,iso,max(checks),change]);out[mode]=y
  if not part.exists():save('partial'+str(card)+mode,y=y,signature=key)
 save('modes'+str(card),**out,signature=key)
 write('modes'+str(card),logs,'random method windows original_error isolation conservation change')
 print('complete')
if __name__=='__main__':main(int(sys.argv[1]))

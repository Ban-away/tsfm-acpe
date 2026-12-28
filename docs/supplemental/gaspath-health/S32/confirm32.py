from memory32 import paths
from base32 import *
from encode21 import net21,torch
@torch.inference_mode()
def main(card):
 guard=lock('confirm'+str(card));w=np.load(R/'secondary.npz');m=net21(card)
 key=sig(__file__,R/'secondary.npz',D/'replication.md')
 path=R/f'confirm{card}.npz'
 if path.exists():
  assert str(np.load(path)['signature'])==key;return
 x,base=coords(w['x'].astype(float))
 q=list(m.chronos_config.quantiles).index(.5);width=x.shape[1];assert width==5
 logs=[];out={};checks=[]
 def call(x):
  a=torch.as_tensor(x,device='cuda',dtype=torch.float32).reshape(-1,64)
  ids=torch.arange(len(a),device=a.device)
  y=m(context=a,group_ids=ids,num_output_patches=6).quantile_preds
  return y[:,q,-16:].mean(1).reshape(len(x),width).cpu().numpy()
 original=np.vstack([call(x[i:i+24]) for i in range(0,len(x),24)])
 assert np.isfinite(original).all() and abs(original[0]-call(x[:1])[0]).max()<.001
 out['single']=original;out['base']=base
 if card==0:
  mode='shared'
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
  for i in range(0,len(x),24):y[i:i+24]=call(x[i:i+24])
  for hk in handles:hk.remove()
  assert np.isfinite(y).all();out['shared']=y
 save('confirm'+str(card),**out,signature=key)
 print('complete',card,len(x))
def coords(x):
 v=[np.zeros_like(x[:,:,0])]
 for t in (4,8,16,32):
  a=x[:,:,0].copy();q=np.exp(-1/t)
  for j in range(1,160):a[:,j]=q*a[:,j-1]+(1-q)*x[:,j,0]
  a-=a[:,56:64].mean(1,keepdims=True)
  v.append(.016*a)
 u=np.stack(v,1)
 return x[:,None,:64,3]-u[:,:,:64],u[:,1:,-16:].mean(2)
if __name__=='__main__':main(int(sys.argv[1]))

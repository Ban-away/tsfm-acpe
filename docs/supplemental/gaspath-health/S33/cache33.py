from core33 import *
from encode21 import torch,net21
def tail(net,h,loc,scale):
 u=net.encoder.final_layer_norm(net.encoder.block[-1].layer[2](h))
 q=list(net.chronos_config.quantiles).index(.5)
 z=net.output_patch_embedding(u).reshape(*u.shape[:-1],-1,16)[...,q,:]
 return (torch.sinh(z)*scale[...,None]+loc[...,None]).mean(-1)
@torch.no_grad()
def extract(net,x):
 v=[];a=torch.as_tensor(x,device='cuda',dtype=torch.float32).reshape(-1,64)
 loc,sd=net.instance_norm(a)[1]
 def grab(layer,args):v.append(args[0][:,-1].clone())
 hook=net.encoder.block[-1].layer[2].register_forward_pre_hook(grab)
 try:z=net(context=a,group_ids=torch.arange(len(a),device=a.device),num_output_patches=6).quantile_preds
 finally:hook.remove()
 y=z[:,list(net.chronos_config.quantiles).index(.5),-16:].mean(1)
 h=v[0];b=tail(net,h,loc.flatten(),sd.flatten())
 err=(b-y).abs().max().item()
 assert err<.0005,err
 return h.cpu().numpy().reshape(len(x),5,-1),loc.cpu().numpy().reshape(len(x),5),sd.cpu().numpy().reshape(len(x),5),y.cpu().numpy().reshape(len(x),5),err
def run(card):
 guard=lock('cache'+str(card));d=get()
 key=sig(__file__,D/'core33.py',S/'input.npz',S/'secondary.npz',D/'plan.md')
 out=R/f'cache{card}.npz'
 if out.exists():
  assert str(np.load(out)['signature'])==key;return
 x,base=coords(d['x'].astype(float))
 raw=d['x'][:16].astype(float);raw[:,64:,3]+=300
 assert np.array_equal(x[:16],coords(raw)[0])
 net=net21(card)
 orig=np.vstack([np.load(S/f'thermal{card}.npz')['delta'][:,::2],np.load(S/f'confirm{card}.npz')['single']])
 a,b,c,y,e=extract(net,x[:1]);u=extract(net,x[:18])
 iso=np.max(abs(a-u[0][:1]))
 assert iso<.001,iso
 H=np.empty((len(x),5,768),'f');L=np.empty((len(x),5),'f');C=L.copy();Y=L.copy();mx=[]
 for i in range(0,len(x),24):
  sl=slice(i,i+24)
  H[sl],L[sl],C[sl],Y[sl],e=extract(net,x[sl]);mx.append(e)
  if i%9600==0:print(card,i,flush=True)
 err=abs(Y-orig).max()
 assert np.isfinite(H).all() and err<.001,err
 save('cache'+str(card),H=H,L=L,C=C,Y=Y,signature=key)
 write('cache'+str(card),[[card,len(Y),iso,err,max(mx)]],'random windows isolation prior tail')
 print('complete',card,err,max(mx))
if __name__=='__main__':run(int(sys.argv[1]))

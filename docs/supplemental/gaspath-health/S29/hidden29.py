"""Only new quantities are the internal group states and predictions at new locations."""
from common29 import *
from model28 import torch,model
from project28 import projected
@torch.inference_mode()
def extract(net,w,mode,B):
 z,b=projected(w,mode,B)
 n,t,c=z.shape;k=(t-64)//16
 x=torch.as_tensor(z.transpose(0,2,1).copy(),device='cuda',dtype=torch.float32).reshape(n*c,t)
 ids=torch.arange(n,device='cuda').repeat_interleave(c)
 h=[]
 def capture(layer,args):
  h.append(args[0][3::c,-1].clone())
 handle=net.encoder.block[-1].layer[2].register_forward_pre_hook(capture)
 try:outputs,stats,_,_=net.encode(context=x[:,:64],group_ids=ids,num_output_patches=k,future_covariates=x[:,64:])
 finally:handle.remove()
 y=outputs[0][:,-1]
 p=net.output_patch_embedding(y)
 q=net.instance_norm.inverse(p,stats).reshape(n,c,-1,16)[:,3:]
 v=q[:,:,list(net.chronos_config.quantiles).index(.5)].mean(-1).cpu().numpy()+b[:,-16:].mean(1)
 v[:,1:]-=v[:,1:].mean(-1,keepdims=True)
 u=net.encoder.final_layer_norm(net.encoder.block[-1].layer[2](h[0]))
 return v,h[0].cpu().numpy(),float((u-y[3::c]).abs().max())
def main(card):
 name=['commonP','commonNP'][card];guard0=guard('encode'+str(card))
 w,g,f,t=dataset()
 tr=f==0;xx,y=signals(w[tr]);B=solve(bank(xx if card==1 else xx[:,:,:1]),y,g[tr]);B[:,1:]=0
 old=np.load(O/(name+'.npz'));assert np.array_equal(old['t'],t[f<3])
 net=model();rows=[];print('begin',name,len(t),torch.cuda.get_device_name(),flush=True)
 for h in (32,96):
  sig=signature(__file__,D/'common29.py',D/'protocol.md',O/(name+'.npz'),R/'grid.npz',Path('reports/s28_codex/project28.py'),Path('reports/s28_codex/model28.py'))
  dst=R/f'{name}_{h}.npz'
  if dst.exists():
   z=np.load(dst);assert z['sig']==sig and np.array_equal(z['t'],t);rows.append([name,*z['row']]);continue
  H=np.empty((len(w),768),'f');V=np.empty((len(w),9))
  err=leak=0.
  for j in range(0,len(w),48):
   q=w[j:j+48,:64+h];a,u,e=extract(net,q,name,B);err=max(err,e)
   H[j:j+48]=u;V[j:j+48]=a
   if j in [0,48*(np.sum(f<3)//48),48*(np.sum(f<2)//48)]:
    z=q.copy();z[:,64:,-8:]+=np.arange(8)+33;z[:,64:,9:11]-=37
    if card==0:z[:,64:,4:7]+=44
    v,a1,_=extract(net,z,name,B)
    leak=max(leak,abs(a1-u).max(),abs(v-a).max())
   if j%9600==0:print(name,h,j,err,leak,flush=True)
  prior=np.max(abs(V[f<3]-old['pred'][:,int(h==96)]))
  assert np.isfinite(V).all() and np.isfinite(H).all() and err<.0002 and prior<.0002 and leak<1e-7,(err,prior,leak)
  row=[h,len(t),prior,err,leak]
  V[f<3]=old['pred'][:,int(h==96)]
  atomic(dst,t=t,H=H,v=V,row=row,sig=sig);rows.append([name,*row])
  print('saved',row,flush=True)
 write('cache'+str(card),rows,'mode horizon points prior_error ff_error leak')
 print('COMPLETE',name)
if __name__=='__main__':main(int(sys.argv[1]))

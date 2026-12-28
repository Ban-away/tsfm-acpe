"""Only new quantities are cached. S26 residuals remain the fixed observations."""
from base27 import *
from net23 import model,make,torch
import time
@torch.inference_mode()
def extract(m,w,k):
 n=len(w);x=make(w[:,:64+16*k],True)
 x=torch.as_tensor(x.transpose(0,2,1).copy(),device='cuda',dtype=torch.float32).reshape(n*12,-1)
 group=torch.arange(n,device='cuda').repeat_interleave(12)
 collect=[]
 def capture(layer,args):
  collect.append(args[0][:,-1].clone())
 handle=m.encoder.block[-1].layer[2].register_forward_pre_hook(capture)
 try:outputs,stats,_,_=m.encode(context=x[:,:64],group_ids=group,future_covariates=x[:,64:],num_output_patches=k)
 finally:handle.remove()
 h=collect[0];b=outputs[0][:,-1]
 p=m.output_patch_embedding(b)
 z=m.instance_norm.inverse(p,stats).reshape(n,12,-1,16)[:,4:]
 ix=[list(m.chronos_config.quantiles).index(q) for q in [.1,.5,.9]]
 z=z[:,:,ix].mean(-1)
 med=z[:,:,1];med=med-med.mean(1,keepdim=True)
 width=(z[:,:,2]-z[:,:,0]).abs()
 norm=m.encoder.final_layer_norm(m.encoder.block[-1].layer[2](h))
 return h.reshape(n,12,-1)[:,4:].cpu().numpy(),width.cpu().numpy(),med.cpu().numpy(),float((norm-b).abs().max())
def main(card):
 guard=lock('ex'+str(card));start=time.time();a=np.load(O/'aligned.npz')
 w=a['w'][card::2].copy();t=a['t'][card::2];m=model();rows=[]
 print('source',len(w),torch.cuda.get_device_name())
 for k in (6,2):
  dst=R/f'h{k}_{card}.npz';old=O/f'power{k}_{card}.npz'
  key=sig(__file__,old,Path('models/chronos-2/config.json'))+str(a['sig'])
  if dst.exists():
   x=np.load(dst);assert x['sig']==key and np.array_equal(x['t'],t);rows.append(x['row'].tolist());continue
  pred=np.load(old);assert np.array_equal(pred['t'],t)
  base=pred['v'][:,3:]
  test=w[:8].copy();h0,s0,p0,_=extract(m,test,k)
  test[:,64:,2:]+=37
  h1,s1,p1,_=extract(m,test,k)
  hidden=max(abs(h0-h1).max(),abs(s0-s1).max(),abs(p0-p1).max());assert hidden<1.e-6
  H=np.empty((len(w),8,768),'f');W=np.empty((len(w),8),'f')
  err=decode=0.
  for j in range(0,len(w),32):
   sel=slice(j,j+32)
   H[sel],W[sel],p,e=extract(m,w[sel],k)
   decode=max(e,decode);err=max(err,abs(p-base[sel]).max())
   if j%4800==0:print('hidden',k,j,round(time.time()-start),err)
  assert np.isfinite(H).all() and np.isfinite(W).all() and err<.002 and decode<.001
  row=[card,k,len(w),err,hidden,decode]
  save(dst,H=H,width=W,t=t,sig=key,row=row);rows.append(row);print('saved',row)
 write('cache'+str(card),rows,'worker patch samples original_error future_error tail_error')
 print('COMPLETE',card)
if __name__=='__main__':main(int(sys.argv[1]))

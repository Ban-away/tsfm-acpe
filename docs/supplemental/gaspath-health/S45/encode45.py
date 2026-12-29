"""Subtract a common load response before Chronos-2 normalization. Keep future responses masked."""
from common45 import *
from encode21 import net21,torch
from cache44 import capture
import time
@torch.inference_mode()
def main(card):
 assert card in (0,1)
 key='frozen'+str(card);lk=lock(key)
 if (R/(key+'.npz')).exists():raise RuntimeError('do not repeat')
 d=data();ix=d['first']
 x=d['x'][ix].copy();s=np.load(R/'path.npz')['off'][ix]
 assert (x[:,320:,1:]==0).all()
 m=net21(card);fast=capture(m)
 def run(a):return fast(a)[1].cpu().numpy()
 j=np.array([0,223,5300,12346,24233,48081])
 old=abs(run(x[j])-np.load(f'runs/s36_codex/net{card}.npz')['native'][ix[j]]).max()
 x[:,:320,1:]-=s[:,:320]
 z=x[j].copy();out=run(z)
 q=torch.as_tensor(z,device='cuda').transpose(1,2)
 hist=q[:,:,:320].reshape(-1,320)
 past=q[:,:,320:].clone();past[:,1:]=torch.nan
 res=m(context=hist,group_ids=torch.arange(len(z),device='cuda').repeat_interleave(4),
       future_covariates=past.reshape(-1,96),num_output_patches=6)
 nat=res.quantile_preds[:,10].reshape(-1,4,6,16).mean(-1)[:,1:].cpu().numpy()
 delta=abs(nat-out).max()
 solo=abs(run(z[:1])-out[:1]).max()
 z[:,320:,1:]=999
 leak=abs(run(z)-out).max()
 print('checks',card,old,delta,solo,leak,flush=True)
 assert leak==0 and max(old,delta,solo)<.003
 tic=time.monotonic();val=np.empty((len(ix),3,6),'f')
 for i in range(0,len(x),96):
  u=run(x[i:i+96])
  val[i:i+len(u)]=u
  if i%4800==0:print(i,len(x),time.monotonic()-tic,flush=True)
 assert np.isfinite(val).all()
 pred=val[d['inv']].transpose(0,2,1)
 save(key,pred=pred,signature=sig(__file__,D/'design.md',D/'split45.py'))
 write(key,[[card,len(val),len(pred),old,delta,solo,leak]],'backbone unique_windows windows raw_error official_error solo_error mask_error')
 print('complete',card,len(val),time.monotonic()-tic)
if __name__=='__main__':main(int(sys.argv[1]))

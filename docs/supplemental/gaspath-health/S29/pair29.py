"""Only recompute absent keys. Short-history difference head excludes absolute temperatures."""
from hidden29 import extract
from fit29 import *
def main(card):
 lock=guard('pair'+str(card));dst=R/f'pairs{card}.npz'
 sig=signature(__file__,D/'pair.md',D/'buildpair29.py',D/'anchor29.py',R/'pair_index.npz',R/'pair_jobs.npz',*[R/f'plain0_{k}.pt' for k in seeds])
 if dst.exists():
  assert np.load(dst)['sig']==sig;print('cached pair',card);return
 meta=dict(np.load(R/'pair_jobs.npz'));ids=meta['new'][card::2]
 v=np.load(R/'pair_samples.npy',mmap_mode='r')
 w,g,f,t=load();x,y=signals(w[f==0]);B=solve(bank(x[:,:,:1]),y,g[f==0]);B[:,1:]=0
 net=model();tower=nn.Sequential(net.encoder.block[-1].layer[2],net.encoder.final_layer_norm)
 tower.requires_grad_(False).eval();key=signature_fit(0)
 heads=[]
 for seed in seeds:
  m=Thermal('plain',16,5).cuda()
  z=torch.load(R/f'plain0_{seed}.pt',map_location='cpu',weights_only=True)
  assert z['signature']==key;m.load_state_dict(z['weights']);heads.append(m.eval())
 @torch.inference_mode()
 def forward(b):
  out,h,_=extract(net,b,'commonP',B)
  x,k,l=construct(b,1,B)
  args=[ten(h),ten(x[:,1]),ten(k[:,1]),ten(l[:,1]),ten(out[:,0]),tower]
  preds=torch.stack([m(*args)[0] for m in heads],0).mean(0).cpu().numpy()
  return np.stack([l[:,1],out[:,0],preds],1)
 check=[];vec=[]
 for i in range(0,len(ids),48):
  b=v[ids[i:i+48]]
  u=forward(b);vec.append(u)
  if i%4800==0:
   a=b.copy();a[:,:,9:]+=2;d=forward(a)
   z=b.copy();z[:,64:,9:]-=17;z[:,64:,4:7]+=3;test=forward(z)
   check.append([len(b),np.max(abs(d-u)),np.max(abs(test-u))])
   print('pair',card,i,len(ids),check[-1],flush=True)
 a=np.array(check)
 assert a[:,1:].max()<1.e-4
 val=np.concatenate(vec);assert np.isfinite(val).all()
 atomic(dst,sig=sig,ids=ids,values=val)
 write('paircheck'+str(card),[[card,len(ids),int(a[:,0].sum()),*a[:,1:].max(0)]],'worker new verified offset leak')
 print('COMPLETE pairs',card)
if __name__=='__main__':main(int(sys.argv[1]))

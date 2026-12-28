from base32 import *
from encode21 import net21,torch
def paths(d):
 x=d['x'].astype(float);g=d['g'];p=d['p'];y=d['y']
 k=p==0;_,i,n=np.unique(g[k],return_inverse=True,return_counts=True)
 wt=1/n[i]/len(n)
 u=x[:,:,0];series=[np.zeros_like(u)];coeff=[]
 for t in (4,8,16,32):
  a=u.copy();q=np.exp(-1/t)
  for j in range(1,160):a[:,j]=q*a[:,j-1]+(1-q)*u[:,j]
  a-=a[:,56:64].mean(1,keepdims=True)
  m=a[k,-16:].mean(1)
  b=(wt*m)@y[k]/((wt*m)@m)
  coeff.append([t,b]);series.extend([b*a,.016*a])
 v=np.stack(series,1)
 return x[:,None,:64,3]-v[:,:,:64],v[:,:,-16:].mean(2),coeff
@torch.inference_mode()
def main(card):
 hold=lock('thermal'+str(card));d=data()
 key=sig(__file__,R/'input.npz',D/'memory.md')
 path=R/f'thermal{card}.npz'
 if path.exists():
  assert str(np.load(path)['signature'])==key;return
 x,base,coef=paths(d)
 net=net21(card);q=list(net.chronos_config.quantiles).index(.5)
 def call(x):
  a=torch.as_tensor(x,device='cuda',dtype=torch.float32)
  # One series per group. No other window as a covariate.
  ids=torch.arange(len(a),device=a.device)
  y=net(context=a,group_ids=ids,num_output_patches=6).quantile_preds
  return y[:,q,-16:].mean(1).cpu().numpy()
 z=x.reshape(-1,64);out=np.empty(len(z))
 for i in range(0,len(z),128):
  out[i:i+128]=call(z[i:i+128])
  if i%64000==0:print(i,flush=True)
 assert np.isfinite(out).all()
 error=abs(out[0]-call(z[:1])[0]);assert error<.0005
 save('thermal'+str(card),origin=base,delta=out.reshape(base.shape),signature=key)
 write('thermal'+str(card),[[card,len(z),error]],'random trajectories isolated')
 if not card:write('slopes',coef,'seconds slope')
 print('complete',card)
if __name__=='__main__':main(int(sys.argv[1]))

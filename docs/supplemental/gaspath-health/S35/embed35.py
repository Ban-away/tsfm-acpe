from common35 import *
from encode21 import torch,net21
@torch.inference_mode()
def main(card):
 h=lock('pca'+str(card));d=data();x=d['x'];tr=np.flatnonzero(d['p']==0)
 assert np.all(x[:,320:,1:]==0)
 key=sig(__file__,R/'bench.npz',D/'common35.py',D/'protocol.md')
 out=R/f'pca{card}.npz'
 if out.exists():
  assert str(np.load(out)['key'])==key
  print('existing');return
 model=net21(card)
 def call(z):
  a=torch.tensor(z,device='cuda').transpose(1,2).reshape(-1,416)
  f=a[:,320:].clone();f[torch.arange(len(f))%4!=0]=torch.nan
  ids=torch.arange(len(z),device='cuda').repeat_interleave(4)
  E,ls,mask,n=model.encode(context=a[:,:320],future_covariates=f,group_ids=ids,num_output_patches=6)
  assert n==20
  state=E.last_hidden_state.reshape(len(z),4,27,768)
  return torch.cat([state[:,:,:20],state[:,:,21:]],2)
 def batch(v):
  for j in range(0,len(v),24):yield v[j:j+24]
 v=np.random.default_rng(42).choice(tr,320,replace=False)
 test=x[v[:3]].copy();single=call(test[:1]);both=call(test)
 err=(single-both[:1]).abs().max().item()
 test[:,320:,1:]=999
 leak=(both-call(test)).abs().max().item()
 assert err<.001 and leak==0,(err,leak)
 print('checks',err,leak)
 save('probe'+str(card),key=key,errors=[err,leak])
 t=torch.cat([call(x[ids]) for ids in batch(v)])
 u=t.flatten(0,2).double();mean=u.mean(0);C=(u-mean).T@(u-mean)/len(u)
 value,V=np.linalg.eigh(C.cpu().numpy())
 V=V[:,-32:];V*=np.sign(V[np.argmax(abs(V),0),np.arange(32)])
 V=torch.tensor(V,dtype=torch.float32,device='cuda');mean=mean.float()
 encode=lambda y:((y-mean)@V).cpu().numpy()
 disk=R/f'tmp{card}.npy'
 z=np.lib.format.open_memmap(disk,mode='w+',dtype='f',shape=(len(x),4,26,32));z[v]=encode(t)
 idx=np.setdiff1d(np.arange(len(x)),v)
 for k,ids in enumerate(batch(idx)):
  z[ids]=encode(call(x[ids]))
  if k%250==0:print(k,len(idx))
 assert np.isfinite(z).all()
 save('pca'+str(card),key=key,z=z,basis=V.cpu().numpy(),mean=mean.cpu().numpy())
 write('pca'+str(card),[[card,len(z),len(v),err,leak,value[-32:].sum()/value.sum()]],'random windows fitted isolation leakage explained')
 del z;disk.unlink()
 print('complete')
if __name__=='__main__':main(int(sys.argv[1]))

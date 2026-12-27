from fit10 import *
def thermal(ids,ss):
 # Strictly pre-event. No post-event targets or inlet data.
 w=raw[ids,192:256]
 A=np.stack([w[:,:,4]/np.sqrt((w[:,:,6]+273.15)/288.15),w[:,:,5]*1000,w[:,:,9]],2)
 r=A[:,-8:].mean(1)
 B=np.stack([r-A[:,-16:-8].mean(1),r-A[:,-32:-16].mean(1),r-A[:,:32].mean(1)],2)
 # Saturating and decaying continuation of pre-event trends, zero at onset.
 phi=np.stack([1-np.exp(-ss/v) for v in [8,32,64]],1)
 return (B[:,None,:,:,None]*phi[None,:,None,None,:]).reshape(len(ids),len(ss),-1)
def run(h):
 guard=lock('state'+str(h))
 path=R/f'state{h}.npz'
 if path.exists():return
 ids,ss,g,(tr,ca,te),Y,P,H=align(h)
 def gpu(a):return torch.as_tensor(a,dtype=torch.float64,device='cuda')
 def standard(v):
  z=v.reshape(-1,v.shape[-1]);sub=v[tr].reshape(-1,v.shape[-1])
  return gpu(np.clip((z-sub.mean(0))/sub.std(0).clip(1e-6),-10,10)/np.sqrt(v.shape[-1]))
 p=standard(P);p=torch.cat([p,torch.ones_like(p[:,:1])],1)
 mask=torch.as_tensor(np.repeat(tr,len(ss)),device='cuda')
 _,inv,cnt=np.unique(g[tr],return_inverse=True,return_counts=True)
 wt=gpu(np.repeat(1/cnt[inv],len(ss)));wt=wt/wt.sum()
 y=gpu(Y[tr].reshape(-1,4))
 def train(F,response):
  b=F[mask];G=b.T*wt
  gram=G@b
  mats=gram[None]+torch.eye(len(G),device='cuda',dtype=F.dtype)[None]*gpu(lam)[:,None,None]
  W=torch.linalg.solve(mats,(G@response)[None].expand(len(lam),-1,-1))
  pred=(F@W).cpu().numpy().reshape(len(lam),len(Y),len(ss),4)
  assert np.isfinite(pred).all()
  return pred
 def choose(options,idx=None):
  error=abs(options[:,ca]-Y[ca]).mean(2).transpose(1,0,2)
  score=meanby(error,g[ca]).mean(0)
  if idx is None:idx=score.argmin(0)
  return np.stack([options[r,:,:,k] for k,r in enumerate(idx)],2),idx
 result={};weights=[]
 B=thermal(ids,ss);M=standard(B)
 phys=np.load(R/f'fit{h}.npz')['phys']
 # Separate gains of mechanical, thermal and combined history features.
 result['phys']=phys
 for name,z in [('mechanical',standard(B[:,:,:18])),('thermal',standard(B[:,:,18:])),('combined',M)]:
  pred=train(torch.cat([p,z],1),y)
  result[name],_=choose(pred)
 hist=standard(H)
 for rd in range(4):
  a=np.load(R/f'enc{rd}.npz');lut=np.full((len(raw),97),-1,int)
  i,j=a['rows'].T;lut[a['ids'][i],j]=np.arange(len(i))
  pos=lut[ids[:,None],ss[None,:]]
  assert (pos>=0).all()
  # Causal contrast of current state and delayed history rather than a duplicate-value residual.
  f=standard(a['vanilla0'][pos])
  delay='directed3' if h==32 else 'directed7'
  r=standard(a[delay][pos].astype(float)-a['directed0'][pos].astype(float))
  for feature,Z in [('frozen',f),('change',r),('both',torch.cat([f,r],1)/np.sqrt(2))]+([('history',hist)] if rd==0 else []):
   for name in ['phys','combined']:
    ref=result[name]
    d=gpu((Y[tr]-ref[tr]).reshape(-1,4))
    correction=train(Z,d)
    choices=np.concatenate([ref[None],ref[None]+correction],0)
    pred,idx=choose(choices)
    key=f'{name}_{feature}_{rd}'
    result[key]=pred;weights.append([h,key,*idx])
    # Force the weakest nonzero correction separately, to expose fallback.
    result[key+'_weak']=choices[-1]
 pd.DataFrame(weights,columns='seconds method speed pressure temp trim'.split()).to_csv(D/f'choice{h}.csv',index=False)
 atomic(path,ids=ids,ss=ss,**result);print('COMPLETE',h)
if __name__=='__main__':run(int(sys.argv[1]))

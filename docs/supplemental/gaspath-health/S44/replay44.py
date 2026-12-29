"""Check saved weights independently with literal second-by-second updates and the frozen FFN."""
from common44 import *
from encode21 import torch,net21
from torch.nn.functional import linear
@torch.no_grad()
def replay(card):
 lock0=lock('replay'+str(card));net=net21(card);ff=net.encoder.block[-1].layer[2];B=dict(np.load(R/'basis.npz'));d=data()
 methods=['random','random_out','random_template'] if card else ['internal','shared','instant','reset','outside','bare','template']
 U=np.unique(d['g'])
 ix=np.unique([a for k in U for a in (np.flatnonzero(d['g']==k)[0],np.flatnonzero(d['g']==k)[-1],np.argmax(d['span']*(d['g']==k)))])
 ten=lambda x:torch.as_tensor(x,device='cuda',dtype=torch.float32)
 raw=ten(np.load(R/f'pre{card}.npy',mmap_mode='r')[d['inv'][ix]])
 c=ten(B['context'][ix]);P=d['x'][ix,:,0].astype(float)/20
 rows=[]
 for name in methods:
  h=raw if name!='bare' else torch.zeros_like(raw)
  s=torch.linalg.vector_norm(h,dim=-1,keepdim=True)/(768**.5) if name!='bare' else 1.
  key=name if name in ['shared','instant','reset'] else 'specific'
  tau=[1]*3 if key=='shared' else [0]*3 if key=='instant' else [0,0,6]
  a=np.array([np.exp(-1/k) if k else 0 for k in tau])[None,:,None]
  for seed in range(440,445):
   f=name+'_'+str(seed)
   sd=torch.load(R/(f+'.pt'),map_location='cuda',weights_only=True)
   def proj(x,part):return linear(x,sd[part+'.weight'],sd.get(part+'.bias'))
   q=(proj(h/s,'query')+proj(c,'hist')[:,None,None,:]+sd['code']).tanh()
   rates=proj(q,'rate').cpu().numpy().astype(float)
   gains=np.concatenate([np.ones_like(rates[...,:1]),rates],-1)
   z=gains[:,0]*P[:,0,None,None];states=[]
   for t in range(416):
    b=max(0,(t-320)//16)
    if key=='reset' and t>320 and t%16==0:z=np.zeros_like(z)
    z=z+(1-a)*(gains[:,b]*P[:,t,None,None]-z)
    if t>=312:states.append(z)
   u=np.stack(states,1)
   v=ten(u[:,8:].reshape(len(u),6,16,3,-1).mean(2)-u[:,:8].mean(1,keepdims=True))
   add=.15*s*proj(v,'up')
   at=sd['mean_hidden']*s if name.endswith('template') else h
   if name in ['outside','random_out','bare']:delta=add
   else:delta=ff(at+add)-ff(at)
   z0=ten(B['k_'+key])*v[...,0]+proj(q,'origin').squeeze(-1)
   res=z0+proj(delta/s,'read').squeeze(-1)
   target=np.load(R/(f+'.npz'))['pred'][ix]
   err=abs(target-res.cpu().numpy()*B['scale']).max((0,1))
   assert (err<.003).all(),(f,err)
   rows.append([name,seed,len(ix),*err])
 write('replay'+str(card),rows,'method seed windows speed pressure temperature')
 print('done',len(rows),len(ix))
if __name__=='__main__':replay(int(sys.argv[1]))

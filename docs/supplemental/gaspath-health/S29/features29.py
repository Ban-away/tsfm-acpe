"""Only conditioning inputs up to the end of each patch and history before the change."""
from common29 import *
def construct(w,nc,B):
 x,y=signals(w)
 v=x[:,:,:nc];n=len(x)
 # History only for the target. Include rate and short-run variability, not absolute temperature.
 u=center(np.concatenate([x,y[:,:,:1]],-1)[:,:64])/np.array([100,30,10,2])
 initial=x[:,56:64].mean(1)
 A=np.column_stack([(initial[:,0]-4500)/1000,(initial[:,1]-12500)/400,(initial[:,2]-900)/120,
  u[:,:32].mean(1),u[:,32:56].mean(1),u.std(1)])
 tok=[];features=[];pred=[]
 for end in (96,160):
  h=v[:,:end]
  z=bank(h)
  linear=z[:,-16:].mean(1)@B
  pred.append(linear[:,0])
  r=z.reshape(n,end,4,nc)/np.array([100,30,10])[:nc]
  last=r[:,-16:]
  # 4 separate memory speeds at the same clock, not a shift between channels.
  dyn=np.concatenate([last.mean(1),last[:,-4:].mean(1)-last[:,:4].mean(1),
        np.ptp(r[:,64:],axis=1),r[:,64:].mean(1),np.mean(abs(np.diff(r[:,63:],axis=1)),axis=1)*10],axis=-1)
  tok.append(np.arcsinh(dyn))
  D=np.column_stack([np.full(n,-1 if end==96 else 1),A])
  features.append(np.arcsinh(D))
 return np.stack(features,1).clip(-4,4),np.stack(tok,1).clip(-5,5),np.stack(pred,1)
def inputs(card,w,g,f):
 nc=[1,3][card];tr=f==0
 x,y=signals(w[tr])
 B=solve(bank(x[:,:,:nc]),y,g[tr]);B[:,1:]=0
 out=[construct(w[j:j+512],nc,B) for j in range(0,len(w),512)]
 X,K,L=[np.concatenate(x,0) for x in zip(*out)]
 # Test exactly the transformed features, including the 32-second truncation.
 q=np.arange(0,len(w),121);v=w[q].copy();v[:,64:,9:]+=37
 if card==0:v[:,64:,4:7]-=10
 C,T,Z=construct(v,nc,B)
 leak=max(np.max(abs(a[q]-b)) for a,b in zip((X,K,L),(C,T,Z)))
 v=w[q].copy();v[:,96:,1:]+=4;C,T,Z=construct(v,nc,B)
 late=max(np.max(abs(a[q,0]-b[:,0])) for a,b in zip((X,K,L),(C,T,Z)))
 assert leak<1e-8 and late<1e-8,(leak,late)
 return X,K,L,leak,late
def cached(card,t):
 name=['commonP','commonNP'][card]
 data=[np.load(R/f'{name}_{h}.npz') for h in (32,96)]
 assert all(np.array_equal(z['t'],t) for z in data)
 return np.stack([z['H'] for z in data],1),np.stack([z['v'][:,:,] for z in data],1)
def counts(g):
 _,i,n=np.unique(g,return_inverse=True,return_counts=True)
 return 1/n[i]/len(n)
def plain_scale(X,K,e,g,tr):
 # Same thermal features. Fixed ridge penalty, segment-weighted on the fitting period.
 Z=np.concatenate([np.ones((*X.shape[:2],1)),X,K.reshape(*X.shape[:2],-1)],-1)
 y=np.log(.05+abs(e[tr])).ravel()
 v=Z[tr].reshape(len(y),-1)
 wt=np.repeat(counts(g[tr])/2,2)
 penalty=np.eye(v.shape[1])*.01;penalty[0,0]=0
 B=np.linalg.solve((v.T*wt)@v+penalty,(v.T*wt)@y)
 return np.exp((Z@B).clip(-3,2))

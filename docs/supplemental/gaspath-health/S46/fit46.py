"""Common information and a separate robust readout for every time and channel."""
from common46 import *
from scipy.signal import lfilter
def pieces(d):
 x=d['x'];v=d['driver'];past=x[:,:320,1:]-v[:,:320];n=len(x)
 c=d['c']
 a=np.column_stack([c]+[x[:,320-i:320].mean(1) for i in (16,32,64,128,320)]+[past[:,-i:].mean(1) for i in (16,32,64,128,320)])
 long=np.c_[x[:,:320,0].reshape(n,20,16).mean(2),past.reshape(n,20,16,3).mean(2).reshape(n,-1)]
 def blocks(z):return z[:,320:].reshape(n,30,16,-1).mean(2)
 power=x[:,:,0].astype(float)
 r=np.exp(-1/6)
 slow=lfilter([1-r],[1,-r],power-power[:,:1],axis=1)+power[:,:1]
 slow-=slow[:,312:320].mean(1,keepdims=True)
 z=blocks(np.stack([power,power,slow],axis=2))
 driver=blocks(v.astype(float));Y=blocks(x[:,:,1:].astype(float))-driver
 return a,long,z,driver,Y
def methods(card):
 if card==2:return ['common','history']
 suff=['pre','rand'][card]
 return [pre+'_'+suff for pre in ['fine','slow','parallel','joined']]
def blockcols(a,long,z,v,j,net,name):
 power=z[:,:,j];driver=v[:,:,j]
 hist=a if name!='history' else np.c_[a,long]
 ctx=np.c_[(a[:,0]-5000)/1000,(a[:,1]-20)/10,(a[:,2]-100)/5]
 cols=np.concatenate([power[:,:,None],power[:,:,None]*ctx[:,None,:],driver[:,:,None],
  (np.cumsum(driver,1)/np.arange(1,31))[:,:,None],np.diff(driver,axis=1,prepend=0.)[:,:,None]],2)
 if net is not None:
  key=name.split('_')[0]
  v0=net[:,int(key=='joined'),:,:,j].transpose(1,2,0)
  if key=='fine':v0=v0[:,:,:1]
  if key=='slow':v0=v0[:,:,1:]
  cols=np.concatenate([cols,v0],2)
 return hist,cols
def trainmask(d,setting):
 t=d['t'];g=d['g'];f=d['p']==0
 if setting=='allfit':return f
 earliest=sorted(np.unique(g[f]),key=lambda i:t[g==i].min())
 return np.isin(g,earliest[:3])
def solve(hist,cols,y,g,fit,limit):
 import torch
 conv=lambda a:torch.as_tensor(a,dtype=torch.float64,device='cuda')
 m=len(hist);n=hist.shape[1]+cols.shape[2]
 h=conv(hist);c=conv(cols.transpose(1,0,2));w=conv(weights(g[fit]))[None,:]
 ix=conv(np.flatnonzero(fit)).long()
 target=conv(y[fit].T);out=np.empty_like(y)
 roots=[]
 reg=torch.eye(n+1,device='cuda',dtype=torch.float64)*.0053;reg[0,0]=0
 for b in range(0,30,5):
  z=torch.cat([h.expand(5,-1,-1),c[b:b+5]],2)
  u=z.index_select(1,ix)
  mu=(w[:,:,None]*u).sum(1,keepdim=True)
  sd=((w[:,:,None]*(u-mu)**2).sum(1,keepdim=True)).sqrt().clamp(min=1.e-6)
  A=(u-mu)/sd;A=torch.cat([torch.ones_like(A[:,:,:1]),A],2)
  y0=target[b:b+5]
  weight=w
  for _ in range(10):
   H=A.transpose(1,2)*weight[:,None]
   k=torch.linalg.solve(H@A+reg,H@y0[:,:,None])
   weight=w*(limit/(A@k-y0[:,:,None]).squeeze(-1).abs().clamp(min=1.e-7)).clamp(max=1)
  slope=k[:,1:]/sd.transpose(1,2)
  intercept=k[:,:1]-mu@slope
  out[:,b:b+5]=(z@slope+intercept).squeeze(-1).T.cpu().numpy()
  roots.append(torch.cat([intercept,slope],1).squeeze(2).cpu().numpy())
 return out,np.concatenate(roots)
def main(card):
 key='read'+str(card);lk=lock(key)
 if (R/(key+'.npz')).exists():raise RuntimeError('existing fit')
 d=data();a,long,z,v,Y=pieces(d)
 net=np.load(R/f'net{card}.npz')['val'] if card!=2 else None
 rows=[];outputs={};coef={}
 for label in ['allfit','three']:
  fit=trainmask(d,label);g=d['g']
  for name in methods(card):
   k0=label+'_'+name
   est=np.empty_like(Y);params=[]
   for j,L in enumerate([3.,1.,.15]):
    H,Q=blockcols(a,long,z,v,j,net,name)
    est[:,:,j],b=solve(H,Q,Y[:,:,j],g,fit,L)
    params.append(b)
   assert np.isfinite(est).all()
   outputs[k0]=est;coef[k0]=np.stack(params)
   rows.append([label,name,len(set(g[fit])),sum(fit),H.shape[1]+Q.shape[2],len(est)])
   print(label,name,est.shape,flush=True)
 save('param'+str(card),**coef)
 save(key,**outputs)
 write('fit'+str(card),rows,'regime method train_groups train_windows columns windows')
if __name__=='__main__':main(int(sys.argv[1]))

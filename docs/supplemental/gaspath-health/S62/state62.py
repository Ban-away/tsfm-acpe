"""S62: isolated group CV. No calibrated thresholds, past regressors or model outputs."""
from pathlib import Path
import sys, hashlib, itertools
import numpy as np
from scipy.signal import lfilter
D=Path("reports/s62_codex")
R=Path("runs/s62_codex")
grid=np.array([.00053,.0053,.053,.53,5.3,53.,530.])
models="BQUNL"
pairs=list(itertools.combinations(range(4),2))
def stamp():
 return hashlib.sha256((D/'protocol.md').read_bytes()+(D/'state62.py').read_bytes()).hexdigest()
def weights(g):
 _,i,n=np.unique(g,return_inverse=True,return_counts=True)
 return 1/n[i]/len(n)
def groups(z,g):return np.stack([z[g==b].mean(0) for b in np.unique(g)])
def read():
 q=np.load('runs/s36_codex/bench.npz')
 t=np.load('runs/s44_codex/bench.npz')
 d=np.load('runs/s46_codex/episodes.npz')
 j=q['p']==0;i=d['p']==0
 assert not set(q['g'][j])&set(np.r_[q['g'][~j],d['g'][~i]])
 g=d['g'][i];f=d['folds'][i];m=q['g'][j];M=np.unique(m)
 u=d['t'][i];v=t['start'][j]
 assert len(M)==28 and len(set(g))==27 and len(g)==8719 and len(m)==9100
 assert np.diff(np.sort(u)).min()>=1800 and np.all(M[np.searchsorted(M,g)]==g)
 assert np.array_equal(f,np.searchsorted(M,g)%4)
 bounds=[]
 for k in M:
  a=np.r_[u[g==k],v[m==k]];b=np.r_[u[g==k]+800,v[m==k]+416]
  bounds.append([min(a),max(b)])
 bd=np.array(sorted(bounds));gap=min(bd[1:,0]-bd[:-1,1]); assert gap>=0
 x=q['x'][j];y=t['truth'][j]
 assert abs(y[:,-16:].mean(1)-q['y'][j]).max()<1e-4 and not x[:,320:,1:].any()
 data=(x,q['c'][j],y,m,q['dp'][j],np.searchsorted(M,m)%4)
 return data,d['x'][i,:416],d['c'][i],g,f,gap
def smooth(x,tau):
 if tau==0:return x
 a=np.exp(-1./tau)
 return x[:,:1]+lfilter([1-a],[1,-a],x-x[:,:1],axis=1)
def center(x):return x-x[:,312:320].mean(1,keepdims=True)
def means(x):return x[:,320:].reshape(len(x),6,16,-1).mean(2)
def basis(x,c,tau,knots):
 p=x[:,:,0].astype(float)
 X=np.stack([p,*[(p+c[:,0,None]-k).clip(0) for k in knots],p*(c[:,1,None]-20)/10,p*(c[:,2,None]-100)/5],2)
 X=center(X)
 return X,center(smooth(X,tau))
def fitpower(q,held):
 x,c,y,m,dp,mf=q
 tr=~np.isin(mf,held)
 a=tr&(abs(dp)>=60)
 P=x[a,:,0].astype(float);Y=y[a,:,2]
 yy=(Y**2).sum(1).clip(1e-14)
 def err(t):
  b=center(smooth(P,t))[:,320:]
  return 1-(b*Y).sum(1).clip(0)**2/((b*b).sum(1).clip(1e-14)*yy)
 tau=groups(np.stack([err(t) for t in range(61)],1),m[a]).mean(0).argmin()
 knots=np.quantile(c[tr,0],[.2,.4,.6,.8])
 X,H=basis(x[tr],c[tr],tau,knots)
 w=weights(m[tr]).repeat(6)/6
 co=[]
 for j,lim in enumerate((3.,1.,.15)):
  z=means(H if j==2 else X).reshape(-1,7)
  target=y[tr,:,j].reshape(-1,16).mean(1)
  scale=np.sqrt(w@(z*z)).clip(.0001);A=z/scale;wt=w
  for _ in range(10):
   t=A.T*wt;b=np.linalg.solve(t@A+.0053*np.eye(7),t@target)
   wt=w*np.minimum(1,lim/abs(target-A@b).clip(1.e-8))
  co.append(b/scale)
 return tau,knots,np.stack(co,1),m[tr]
def build(x,c,tau,knots,co):
 X,H=basis(x,c,tau,knots)
 dr=np.concatenate([X@co[:,:2],H@co[:,2:]],2).astype('f')
 past=x[:,:320,1:]-dr[:,:320]
 h=past[:,:,2].astype(float);tail=h[:,-16:]
 C=np.column_stack([c]+[x[:,320-k:320].mean(1) for k in (16,32,64,128,320)]+[past[:,-k:].mean(1) for k in (16,32,64,128,320)])
 t=np.arange(16)-7.5
 base=np.c_[C,tail,tail@t/(t@t)]
 p=means(center(smooth(x[:,:,0].astype(float),tau)))[:,:,0]
 v=means(dr[:,:,2].astype(float))[:,:,0]
 a=(c-[5000,20,100])/[1000,10,5]
 z=np.concatenate([p[:,:,None],p[:,:,None]*a[:,None,:],v[:,:,None],(v.cumsum(1)/np.arange(1,7))[:,:,None],np.diff(v,axis=1,prepend=0.)[:,:,None]],2)
 assert base.shape[1]==55 and z.shape[2]==7
 return base,z,h,v
def states(h):
 D=[];e=0.
 for tau in (4,16,64,256):
  a=np.exp(-1/tau)
  s=smooth(h,tau)
  delta=s[:,-1]-s[:,-16:].mean(1)
  W=smooth(np.eye(320),tau)
  coef=W[:,-1]-W[:,-16:].mean(1)
  # independent recurrence on the terminal block, with zero incoming state
  local=lfilter([1-a],[1,-a],h[:,-16:],axis=1)
  carry=(a**16-np.mean(a**np.arange(1,17)))*s[:,-17]
  e=max(e,abs(h@coef-delta).max(),abs(delta-local[:,-1]+local.mean(1)-carry).max(),abs(coef.sum()))
  D.append(delta)
 assert e<1e-7
 return np.array(D).T,e
def features(q,x,c,g,f,held):
 tau,knots,co,trainmap=fitpower(q,held)
 tr=~np.isin(f,held)
 assert not set(trainmap)&set(g[~tr]) and set(g[tr])<=set(trainmap)
 B,z,h,v=build(x,c,tau,knots,co)
 # Negative controls: post-origin measured channels and later power.
 for k in range(6):
  xi=x[::37].copy();xi[:,320:,1:]=123456;xi[:,336+k*16:,0]+=50
  B1,z1,h1,_=build(xi,c[::37],tau,knots,co)
  assert np.array_equal(B1,B[::37]) and np.array_equal(z1[:,:k+1],z[::37,:k+1]) and np.array_equal(h1,h[::37])
 y=means(x[:,:,3].astype(float))[:,:,0]-v
 D0,e=states(h)
 n=h[:,:304].reshape(len(g),4,76).mean(2)
 w=weights(g[tr]);T=np.concatenate([D0,n],axis=1)
 allB=np.concatenate([np.broadcast_to(B,(6,*B.shape)),z.transpose(1,0,2)],2)
 A=[];ortho=0.
 for b in allB:
  C=np.c_[np.ones(len(b)),b]
  scale=np.sqrt(w@(C[tr]**2)).clip(1e-8)
  C=C/scale
  sw=np.sqrt(w[:,None])
  coef=np.linalg.lstsq(C[tr]*sw,T[tr]*sw,rcond=1e-10)[0]
  r=T-C@coef
  ortho=max(ortho,abs((C[tr].T*w)@r[tr]).max());A.append(r)
 assert ortho<1e-7
 A=np.stack(A)
 ratio=np.sqrt((w@(A[:,tr,:4]**2).mean(0))/(w@((D0[tr]-w@D0[tr])**2)))
 ext=dict(Q=A[:,:,:4],U=D0,N=A[:,:,4:],L=h[:,:304])
 return allB,ext,y,tr,[tau,len(set(trainmap)),len(set(g[tr])),tr.sum(),e,ortho,*ratio]
def solve(B,ext,y,g,tr,alphas):
 import torch
 cuda=lambda x:torch.as_tensor(x,device='cuda',dtype=torch.float64)
 w=cuda(weights(g[tr]))[None,:]
 train=torch.as_tensor(tr,device='cuda')
 X=cuda(B)
 if ext is not None:X=torch.cat([X,cuda(ext).expand(6,-1,-1)],2)
 Z=X[:,train];mu=(Z*w[:,:,None]).sum(1,keepdim=True)
 sd=((Z-mu).square()*w[:,:,None]).sum(1,keepdim=True).sqrt().clamp(min=1e-6)
 T=torch.cat([torch.ones_like(X[:,:,:1]),(X-mu)/sd],2)
 A=T[:,train];val=T[:,~train];target=cuda(y[tr].T)
 p=[]
 for alpha in alphas:
  reg=torch.eye(A.shape[2],device='cuda',dtype=torch.float64)*.0053
  reg[0,0]=0
  reg[63:,63:]*=alpha/.0053
  wt=w
  for _ in range(10):
   H=A.transpose(1,2)*wt[:,None,:]
   k=torch.linalg.solve(H@A+reg,H@target[:,:,None])
   wt=w*(.15/(A@k-target[:,:,None]).squeeze(-1).abs().clamp(min=1e-7)).clamp(max=1)
  p.append((val@k).squeeze(2).T.cpu().numpy())
 out=np.stack(p)
 assert np.isfinite(out).all()
 return out
def key(pair):return ''.join(map(str,pair))
def path(held):return R/(key(held)+'.npz')
def get(held):
 with np.load(path(held)) as d:
  assert str(d['signature'])==stamp()
  return dict(d)
def tune(k):
 assert not (R/f'choices{k}.npz').exists() or path((k,)).exists()
 score=[]
 for j in range(4):
  if j==k:continue
  p=get(sorted([k,j]))
  mask=p['fold']==j
  assert not (p['fold'][mask]==k).any() and mask.sum()==[1964,3397,1702,1656][j]
  score.append(groups(p['loss'][mask],p['g'][mask]))
 score=np.concatenate(score).mean(0)
 ids=6-score[:,::-1].argmin(1)
 return ids,score
def fit(card,stage):
 import torch
 assert torch.cuda.device_count()==1 and 'V100' in torch.cuda.get_device_name(0) and __debug__
 print(card,torch.cuda.get_device_name(0),stage,flush=True)
 q,x,c,g,f,gap=read()
 for held in (pairs[card::2] if stage=='inner' else [(card,),(card+2,)]):
  p=path(held)
  if p.exists():get(held);continue
  print('start',held,flush=True)
  B,E,y,tr,audit=features(q,x,c,g,f,held)
  result=dict(g=g[~tr],fold=f[~tr],audit=np.array(audit+[gap]),signature=stamp())
  if stage=='inner':
   loss=[]
   for m in models[1:]:
    pred=solve(B,E[m],y,g,tr,grid)
    loss.append(abs(pred-y[~tr]).mean(-1).T)
   result.update(loss=np.stack(loss,1))
  else:
   ids,score=tune(held[0])
   out=[solve(B,None,y,g,tr,[.0053])[0]]
   for j,m in enumerate(models[1:]):out.append(solve(B,E[m],y,g,tr,[grid[ids[j]]])[0])
   result.update(errors=np.stack(out,1)-y[~tr,None,:],ids=ids,score=score)
  tmp=p.with_suffix('.part.npz')
  np.savez(tmp,**result);tmp.replace(p)
  print('ready',held,flush=True)
if __name__=='__main__':fit(int(sys.argv[1]),sys.argv[2])

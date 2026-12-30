"""Locked 320s linear control, retaining the S46 solver with a second ridge penalty."""
import numpy as np, pandas as pd, torch, sys, os
from pathlib import Path
import common54 as s
from fit54 import oof
from fit46 import weights,pieces
from split45 import apply,estimate
D=Path("reports/s59_linear")
R=Path("runs/s59_linear")
grid=[.00053,.0053,.053,.53,5.3,53.,530.]
def stamp():
 return s.old.sig(D/'protocol.md',D/'linear.py',s.R/'frozen.npz',Path('reports/s45_codex/split45.py'))
def store(p,**kw):
 assert not p.exists()
 t=p.with_suffix('.part.npz')
 np.savez(t,source=stamp(),**kw)
 t.replace(p)
def fetch(p):
 with np.load(p) as z:
  assert str(z['source'])==stamp()
  return dict(z)
def export(name,rows,cols):
 df=pd.DataFrame(rows,columns=cols.split())
 assert len(df) and not df.isna().any().any() and np.isfinite(df.select_dtypes('number')).all().all()
 df.to_csv(D/(name+'.csv'),float_format='%.16g',index=False)
def solve(hist,cols,y,g,fit,limit,alpha):
 import torch
 conv=lambda a:torch.as_tensor(a,dtype=torch.float64,device='cuda')
 m=len(hist);n=hist.shape[1]+cols.shape[2]
 h=conv(hist);c=conv(cols.transpose(1,0,2));w=conv(weights(g[fit]))[None,:]
 ix=conv(np.flatnonzero(fit)).long()
 target=conv(y[fit].T);out=np.empty_like(y)
 roots=[]
 reg=torch.eye(n+1,device='cuda',dtype=torch.float64)*.0053;reg[0,0]=0
 # 38 common + last 16 precede the extra 304 samples
 assert hist.shape[1]==358
 reg[55:359,55:359]=torch.eye(304,device="cuda",dtype=torch.float64)*alpha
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

def fold(k):
 # Rebuild the power path from the training groups only, including all common variables.
 a=s.fitted_data()
 u=np.load('runs/s36_codex/bench.npz')
 ai=np.flatnonzero(u['p']==0)
 m={z:u[z][ai] for z in ('g','c','x')}
 Y=np.load('runs/s44_codex/basis.npz')['Y'][ai]
 M=np.unique(m['g'])
 held=M[k::4]
 ix=np.flatnonzero(~np.isin(m['g'],held))
 d=np.load('runs/s46_codex/episodes.npz')
 i=a['fit'];g=a['g'];train=a['fold']!=k
 assert len(M)==28 and np.array_equal(i,np.flatnonzero(d['p']==0))
 assert not set(M)&set(d['g'][d['p']!=0]) and np.array_equal(g,d['g'][i])
 assert not set(g[~train])&set(g[train]) and np.array_equal(train,~np.isin(g,held))
 assert set(g[train])<=set(m['g'][ix]) and not set(m['g'][ix])&set(held)
 b={z:d[z][i] for z in ('x','c')}
 knots=np.quantile(m['c'][ix,0],[.2,.4,.6,.8])
 co=estimate(m,Y,ix,knots)
 b['driver']=np.concatenate([apply(b,j,knots,co).astype('f') for j in np.array_split(np.arange(len(g)),48)])
 h=b['x'][:,:320,1:]-b['driver'][:,:320]
 prior=np.load(f'runs/s59_tcn/set{k}.npz')
 assert np.array_equal(h,prior['x']) and np.array_equal(prior['tr'],np.flatnonzero(train))
 assert np.array_equal(b['driver'][~train],d['driver'][i[~train]])
 A,H,Z,V,y=pieces(b)
 data=dict(a=A,z=Z,v=V,h=h,y=y,g=g)
 for name in ('a','z','v','h','y'):
  assert np.array_equal(data[name][~train],a[name][~train]),name
 return data,train
def design(a,net,j):
 h,x=s.design(a,net,j,'tail' if net is None else s.pre)
 A=np.c_[h,a['h'][:,:304,j]]
 assert np.array_equal(np.c_[A[:,54:],A[:,38:54]],a['h'][:,:,j])
 return A,x
def fit(a,net,train,alpha,channels):
 beta=[];err=0.
 for j in channels:
  A,X=design(a,net,j)
  pred,q=solve(A,X,a['y'][:,:,j],a['g'],train,(3.,1.,.15)[j],alpha)
  err=max(err,abs(s.predict(A,X,q)-pred).max())
  assert err<1.e-8 and np.isfinite(pred).all()
  beta.append(q)
 return np.stack(beta),err
def infer(a,net,beta):
 return np.stack([s.predict(*design(a,net,j),beta[j]) for j in range(3)],2)
def cv(card):
 for k in (card,card+2):
  a,m=fold(k);g=a['g'][~m]
  for v,alpha in enumerate(grid):
   p=R/f'cv{k}_{v}.npz'
   if p.exists():fetch(p);continue
   q,e=fit(a,None,m,alpha,range(3))
   dif=(infer(a,None,q)[~m]-a['y'][~m])/s.old.amp
   seg=s.old.by(abs(dif).mean(1),g)
   assert seg.shape==((7,7,6,7)[k],3) and np.isfinite(seg).all()
   store(p,row=[k,v,alpha,len(g),len(seg),0,seg.mean(),e])
   print('done',k,v,flush=True)
def select():
 rows=np.array([fetch(R/f'cv{k}_{v}.npz')['row'] for k in range(4) for v in range(len(grid))])
 export('validation',rows,'fold index alpha windows groups overlap loss replay')
 loss=np.average(rows[:,6].reshape(4,-1),axis=0,weights=[7,7,6,7])
 best=min(range(len(grid)),key=lambda j:(loss[j],-grid[j]))
 export('selection',[[v,grid[v],x,int(v==best)] for v,x in enumerate(loss)],'index alpha loss chosen')
 print('selected',best,grid[best],flush=True)
 return best
def final(card):
 v=select_id()
 a=s.fitted_data();m=np.ones(len(a['g']),bool)
 for job in list(dict.fromkeys([('linear',v),('aug',v),('linear',1)]))[card::2]:
  kind,r=job;p=R/f'{kind}{r}.npz'
  if p.exists():fetch(p);continue
  net=oof(s.pre,a)[0] if kind=='aug' else None
  q,e=fit(a,net,m,grid[r],range(3))
  store(p,q=q,err=e)
  print('final',kind,r,e,flush=True)
def select_id():
 x=pd.read_csv(D/'selection.csv')
 return int(x[x.chosen==1].iloc[0]['index'])
def models():
 v=select_id()
 return {'L0':R/'linear1.npz','L':R/f'linear{v}.npz','LT':R/f'aug{v}.npz'}
def seal():
 return s.old.sig(D/'selection.csv',D/'validation.csv',*(models().values()),s.R/'frozen.npz',D/'linear.py',D/'protocol.md')
if __name__=='__main__':
 assert __debug__
 s.frozen(sys.argv[1]=='check')
 if sys.argv[1]=='check':print('frozen')
 elif sys.argv[1]=='select':select()
 elif sys.argv[1]=='seal':
  export('fit',[[k,float(fetch(p)['err'])] for k,p in models().items()],'model replay')
  (R/'seal').write_text(seal())
 else: globals()[sys.argv[1]](int(sys.argv[2]))

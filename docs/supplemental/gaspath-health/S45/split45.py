"""Reference path in physical units. All transformations are fitted before the calibration period."""
from common45 import *
from scipy.signal import lfilter
def signals(d,j,knots):
 x=d['x'][j,:,0].astype(float)
 c=d['c'][j];a=c[:,0,None]+x
 X=np.stack([x,*[(a-k).clip(0) for k in knots],x*(c[:,1,None]-20)/10,x*(c[:,2,None]-100)/5],2)
 X-=X[:,312:320].mean(1,keepdims=True)
 r=np.exp(-1/6)
 H=X[:,:1]+lfilter([1-r],[1,-r],X-X[:,:1],axis=1)
 H-=H[:,312:320].mean(1,keepdims=True)
 return X,H
def estimate(d,Y,j,knots):
 xx,hh=signals(d,j,knots)
 w=weights(d['g'][j]).repeat(6)/6
 V=[]
 for k,b in enumerate((3.,1.,.15)):
  z=(hh if k==2 else xx)[:,320:].reshape(-1,16,7).mean(1)
  y=Y[j,:,k].reshape(-1)
  scale=np.sqrt(w@(z*z)).clip(.0001);a=z/scale
  wt=w
  for _ in range(10):
   t=a.T*wt
   par=np.linalg.solve(t@a+.0053*np.eye(7),t@y)
   wt=w*np.minimum(1,b/abs(y-a@par).clip(1.e-8))
  V.append(par/scale)
 return np.stack(V,1)
def apply(d,j,knots,b):
 x,h=signals(d,j,knots)
 return np.concatenate([x@b[:,:2],h@b[:,2:]],axis=-1)
def main():
 lk=lock('split')
 if (R/'path.npz').exists():raise RuntimeError('already built')
 d=data();Y=np.load(O/'basis.npz')['Y'];p=d['p'];g=d['g'];fit=p==0
 assert np.max(abs(d['y']-Y[:,-1]))<1.e-4
 groups=np.unique(g[fit]);assert len(groups)==28
 off=np.zeros((len(p),416,3),dtype='f')
 splits=[np.flatnonzero(fit&np.isin(g,groups[k::4])) for k in range(4)]+[np.flatnonzero(~fit)]
 assert np.array_equal(np.sort(np.concatenate(splits)),np.arange(len(p)))
 B=[];K=[];rows=[];diag=[]
 for k,j in enumerate(splits):
  tr=np.flatnonzero(fit&~np.isin(g,np.unique(g[j])))
  assert not set(g[tr])&set(g[j])
  knots=np.quantile(d['c'][tr,0],[.2,.4,.6,.8])
  b=estimate(d,Y,tr,knots);B.append(b);K.append(knots)
  for i in range(0,len(j),256):
   ix=j[i:i+256];off[ix]=apply(d,ix,knots,b)
  rows.append([k,len(tr),len(set(g[tr])),len(j),len(set(g[j])),len(set(g[j])&set(g[tr]))])
 assert np.max(abs(off[:,312:320].mean(1)))<.0001
 assert np.max(abs(off[d['first']][d['inv']]-off))<1.e-4
 e=d['x'][:,:320,1:]-off[:,:320]
 for name,sel in masks(d).items():
  for sub,idx in [('active',sel&d['hi']),('all',sel)]:
   for target,st in [('signal',d['x'][idx,:320,1:]),('innovation',e[idx])]:
    u=st.astype(float).std(1)
    diag.append([name,sub,target,len(u),*np.median(u,axis=0),*np.quantile(u,.9,axis=0)])
 save('path',B=B,K=K,off=off,signature=sig(__file__,D/'design.md'))
 write('folds',rows,'partition trainwindows traingroups predictwindows predictgroups intersection')
 write('scale',diag,'phase subset input windows medianN medianP medianT p90N p90P p90T')
 print('ready',len(p),flush=True)
if __name__=='__main__':main()

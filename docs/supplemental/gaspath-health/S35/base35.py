from common35 import *
from robust32 import solve
def summarize(x):
 hist=x[:,:320].reshape(-1,20,16,4).mean(2)
 power=x[:,320:,0].reshape(-1,6,16).mean(2)
 past=x[:,:320,1:].reshape(-1,8,40,3).mean(2)
 return np.c_[x[:,0],hist[:,:,0],power,past.reshape(len(x),24),x[:,-8:,0].mean(1),x[:,-16:,0].mean(1)]
def fit(X,d,tr=None,pen=.0001):
 if tr is None:tr=d['p']==0
 return np.stack([solve(X,d['y'][:,k],d['g'],d['dp'],tr,d['p']>=0,pen,b,1e6) for k,b in enumerate((3.,1.,.15))],1)
def features(x,tr):
 z=np.column_stack([x[:,:320].reshape(-1,5,64,4).mean(2).reshape(len(x),20),*[a.mean(1) for a in np.array_split(x[:,320:,0],5,axis=1)]])
 power=x[:,-16:,0].mean(1)
 hinge=np.c_[z,power,(power[:,None]-np.quantile(power[tr],[.2,.4,.6,.8])[None]).clip(0)]
 X=summarize(x)
 # Explicit linear filters for the response to the observed power change.
 last=x[:,256:]
 kernel=[];memory=[]
 for tau in [4,8,16,32,64,128]:
  rho=np.exp(-1/tau)
  state=np.zeros(len(x));past=x[:,0,0].copy()
  for i in range(1,320):
   past=rho*past+(1-rho)*x[:,i,0]
  term=past*np.mean(rho**np.arange(81,97))
  v=0
  for i in range(320,416):
   state=rho*state+(1-rho)*x[:,i,0]
   if i>=400:v=v+state/16
  kernel.append(v)
  memory.append(term)
 dt=x[:,256:320,1:].reshape(-1,8,8,3).mean(2)[:,:7].reshape(len(x),21)
 short=x[:,256:,0].reshape(-1,20,8).mean(2)
 force=np.column_stack(kernel);carry=np.column_stack(memory)
 fb=np.c_[short,dt,force+carry]
 old=x[:,:256,1:].reshape(-1,16,16,3).mean(2)
 j=np.arange(16)-15
 A=np.exp(16*j[None]/np.array([[128],[32]]));A/=A.sum(1,keepdims=True)
 slow=np.einsum('ki,nij->nkj',A,old).reshape(len(x),6)
 return dict(time5=z,power5=hinge,fir=X,lag=fb,free=np.c_[short,dt,force,carry],slow=np.c_[short,dt,force,carry,slow])
def main():
 h=lock('base')
 if (R/'base.npz').exists():raise RuntimeError('existing fit')
 d=data();tr=d['p']==0;u=features(d['x'].astype(float),tr);y=d['y']
 p={k:fit(v,d) for k,v in u.items()};print('regression complete')
 from scipy.spatial.distance import cdist
 z=u['time5'];w=weights(d['g'][tr]);scale=(w@((z[tr]-w@z[tr])**2))**.5
 a=z/scale.clip(1e-8);ref=a[tr];pred=np.empty_like(y)
 for j in range(0,len(z),256):
  dist=cdist(a[j:j+256],ref,metric='sqeuclidean');idx=np.argpartition(dist,14,axis=1)[:,:15]
  pred[j:j+256]=np.median(y[tr][idx],axis=1)
 p['neighbor']=pred
 assert all(np.isfinite(v).all() for v in p.values())
 save('base',**p);print('complete')
if __name__=='__main__':main()

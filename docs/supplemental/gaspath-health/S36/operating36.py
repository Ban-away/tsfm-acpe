from common36 import *
from base35 import features
from robust32 import solve
PEN=.0053
def design(d):
 x=d['x'].astype(float);tr=d['p']==0
 b=features(x,tr)
 q=x[:,-16:,0].mean(1)
 tau=int(os.getenv('S36_TAU','16'))
 assert tau in (16,32)
 rho=np.exp(-1/tau)
 # Equal to averaging the 16 causal convolution outputs with zero initial state.
 dt=np.arange(80,96)[:,None]-np.arange(96)[None,:]
 coeff=((1-rho)*rho**np.maximum(dt,0)*(dt>=0)).mean(0)
 m=x[:,320:,0]@coeff
 column=41+[4,8,16,32,64,128].index(tau)
 assert np.allclose(m,b['free'][:,column],rtol=1e-10,atol=1e-9)
 m=b['free'][:,column]
 c=d['c']-weights(d['g'][tr])@d['c'][tr]
 factors=(np.c_[q,m][:,:,None]*c[:,None,:]).reshape(len(x),6)
 common=np.c_[b['free'],factors]
 return {'fixed':b['free'],'state':common,'curve':np.c_[common,q*q,abs(q)]}
def predict(X,d,tr=None,te=None):
 if tr is None:tr=d['p']==0
 if te is None:te=d['p']>=0
 return np.stack([solve(X,d['y'][:,k],d['g'],d['dp'],tr,te,PEN/X.shape[1],b,1e6) for k,b in enumerate((3.,1.,.15))],1)
def calibrators(d,m):
 tr=d['p']==0;g=d['g'][tr];w=weights(g)
 e=np.zeros_like(d['y']);seen=np.zeros(len(e),int)
 for f in np.array_split(np.unique(g),7):
  test=np.isin(d['g'],f);assert not (test&~tr).any()
  e[test]=d['y'][test]-predict(m,d,tr&~test,test)
  seen[test]+=1
 assert np.array_equal(seen,tr.astype(int))
 x=d['x'][:,:,0].astype(float)
 peak=np.max(abs(np.diff(x[:,312:].reshape(-1,13,8).mean(2),axis=1)),1)
 z=np.c_[d['span'],abs(x[:,-16:].mean(1)),np.ptp(x[:,:320],axis=1),peak]
 z=np.c_[np.log1p(z/30),d['c'][:,:2]]
 mu=w@z[tr];sd=np.sqrt(w@((z[tr]-mu)**2))
 z=(z-mu)/sd
 y=np.log(np.maximum(abs(e[tr]),.1*np.median(abs(e[tr]),axis=0)))
 y-=w@y
 rows=[];scales={'fixed':np.ones_like(e)}
 for key,k in [('span',1),('load',4),('condition',6)]:
  a=z[tr,:k];H=a.T*w
  b=np.linalg.solve(H@a+np.eye(k)*.01,H@y)
  raw=z[:,:k]@b
  scales[key]=np.exp(raw.clip(np.log(.5),np.log(20)))
  for j,u in enumerate(b):rows.append([key,j,*u])
 write('slopes',rows,'rule feature speed pressure temperature')
 return scales
def main():
 h=lock('operating')
 if (R/'physical.npz').exists():raise RuntimeError('existing fit')
 d=data();B=design(d);m=B['state'];save('regressors',state=m)
 scales=calibrators(d,m);save('scales',**scales)
 out={k:predict(v,d) for k,v in B.items()}
 old=dict(np.load(A/'predictions.npz'));ix=d['p']<4
 assert abs(out['fixed'][ix]-old['free']).max()<1.e-6
 for a in ['split','fir','gru_res','a4_res','lag','whole']:
  u=np.full_like(d['y'],np.nan);u[ix]=old[a]
  out['s35_'+a]=u
 save('physical',**out)
 print('done')
if __name__=='__main__':main()

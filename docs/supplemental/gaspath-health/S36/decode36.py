from common36 import *
from robust32 import solve
from alarm36 import groups,evaluate
def kernel(tau,reverse=False):
 r=np.exp(-16/tau);j=np.arange(6)
 k=np.tril((1-r)*r**(j[:,None]-j))
 if reverse:
  for i in j:k[i,:i+1]=k[i,:i+1][::-1].copy()
 return k
def read(d,card):
 h=lock('decode'+str(card));dest=R/f'read{card}.npz'
 if dest.exists():return
 m=np.load(R/'regressors.npz')['state']
 f=np.load(R/f'net{card}.npz')
 pred=np.load(R/'physical.npz')['state']
 ref=f['hold'][:,2].astype(float);real=f['native'][:,2].astype(float)
 tr=d['p']==0;te=d['p']>=0
 def one(cols,pen):
  x=np.c_[m,cols]
  return solve(x,d['y'][:,2],d['g'],d['dp'],tr,te,pen/x.shape[1],.15,1.e6)
 ext=(real-ref)@kernel(16).T
 vectors={'direct':real[:,-1:], 'hold':ref[:,-1:]}
 for k in ['native','k16','external','k8','k32','old']:
  if k not in f.files and k!='external':continue
  t=f[k][:,2].astype(float)-ref if k!='external' else ext
  vectors[k]=np.c_[ref[:,-1],t[:,-1]]
  if k in ['native','k16','external']:vectors[k+'6']=np.c_[ref,t]
 out={}
 for code,cols in vectors.items():
  for scale,txt in [(1,''),(.1,'_weak'),(10,'_strong')]:
   if scale!=1 and code not in ('k16','native','external'):continue
   y=pred.copy()
   y[:,2]=one(cols,scale*.0053)
   assert np.isfinite(y).all()
   out[('random_' if card else '')+code+txt]=y
 save('read'+str(card),**out)
 print(card,len(out))
def table(d):
 h=lock('contrast')
 q=dict(np.load(R/'physical.npz'))
 out={k:q[k] for k in ('fixed','state')}
 for card in (0,1):out.update(dict(np.load(R/f'read{card}.npz')))
 samples=[];pairs=[];rows=[]
 cp=[('native','state'),('direct','state'),('hold','state'),('k16','state'),('native','direct'),('k16','random_k16'),('native','random_native'),('external','native')]
 for prefix in ['','random_']:
  for tag in ['','6','_weak','_strong']:
   for base in ['native','external']:cp.append((prefix+'k16'+tag,prefix+base+tag))
 for k in ['k8','k32','old']:cp.extend([(k,'native'),('k16',k)])
 for phase,sub,j in groups(d):
  g=d['g'][j];n=len(set(g));seed=np.random.default_rng(202636)
  ids=seed.integers(n,size=(5000,n));values={}
  for key,y in out.items():
   e=abs(d['y'][j,2]-y[j,2])
   a=by(e,g)
   values[key]=a
   samples.append([phase,sub,key,len(e),n,a.mean(),e.mean()])
  for k,c in cp:
   diff=values[k]-values[c]
   ci=np.quantile(diff[ids].mean(1),[.025,.975])
   pairs.append([phase,sub,k,c,n,(diff<0).sum(),diff.mean(),*ci])
  # Difference in improvement under pretraining vs a matched randomly initialized network.
  delta=values['k16']-values['native']-(values['random_k16']-values['random_native'])
  rows.append([phase,sub,n,delta.mean(),*np.quantile(delta[ids].mean(1),[.025,.975])])
 write('internal',samples,'phase subset method windows groups segment_mae pooled_mae')
 write('paired',pairs,'phase subset method control groups wins delta low high')
 write('interaction',rows,'phase subset groups delta low high')
 evaluate({k:out[k] for k in ['native','k16','external','random_k16','hold','direct']},'latent')
if __name__=='__main__':
 d=data()
 if len(sys.argv)>1:read(d,int(sys.argv[1]))
 else:table(d)

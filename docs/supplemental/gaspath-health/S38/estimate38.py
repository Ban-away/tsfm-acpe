"""Equal segment weights, train-only forward tuning. Frozen encoders; double precision ridge."""
from sample38 import D,R,np,pd,table
import sys,torch,time,fcntl
torch.set_num_threads(1)
t=lambda x:torch.as_tensor(x,device='cuda',dtype=torch.float64)
alphas=[.0001,.001,.01,.1,1.]
def arrays():
 a=dict(np.load(R/'sample.npz'));g=a['g'];s=a['i']
 begin=np.flatnonzero(s==0)
 assert len(begin)==75 and np.min(np.diff(np.r_[begin,len(g)]))>=50
 rank=np.cumsum(s==0)-1
 assert np.array_equal(begin[rank],np.arange(len(s))-s)
 return a,begin,rank
def stats(h,Z):
 a=Z/np.array([1000.,10.,1.])
 a=a-np.array([5.,2.5,100.])
 i,j=np.triu_indices(3);quad=np.c_[a,a[:,i]*a[:,j]]
 base=h-Z[:,None,:]
 u=np.c_[base.reshape(len(a),4,16,3).mean(2).reshape(len(a),12),base[:,-1],np.ptp(h,1),np.abs(np.diff(h,axis=1)).mean(1),base[:,-8:].mean(1),base[:,-30:].std(1)]
 dyn=np.c_[quad,u,(u[:,:,None]*a[:,None,:]).reshape(len(a),-1)]
 return a,quad,dyn
def models(card,a):
 lin,quad,dyn=stats(a['h'],a['Z'])
 if card==0:
  yield 'linear',[lin]
  yield 'quadratic',[quad]
  yield 'history',[dyn]
  v=a['guide'];b=v[:,-30:].mean(1)
  ctrl=np.c_[b,b*b,b[:,None]*lin,v[:,-1]-b,v[:,:32].mean(1)-b,np.ptp(v,1)]
  yield 'guide',[np.c_[dyn,ctrl]]
 old=np.load(f'runs/s21_codex/enc{card}.npz')['b']
 yield 'native',[dyn,old]
 # Baseline with same added dimension, no internal intervention.
 P=np.linalg.qr(np.random.default_rng(380).normal(size=(768,256)))[0]
 yield 'product',[dyn,((old@P)[:,:,None]*lin[:,None,:]).reshape(len(lin),-1)]
 with np.load(R/f'enc{card}.npz') as cache:
  for k in ('middle','half','twice','direct','swap','last','outside'):
   yield k,[dyn,cache[k]]
def prefix(f,method,n,card):
 if n==28 or method not in ('middle','half','twice','direct','swap','last','outside','isolated'):return f
 with np.load(R/f'enc{card}_prefix{n}.npz') as a:
  if method=='isolated':
   x=a['middle'];orig=np.load(f'runs/s21_codex/enc{card}.npz')['b'][:len(x)]
   return [x-orig]
  return f[:-1]+[a[method]]
def fit(features,y,begin,rank,n,stop):
 end=begin[n];last=begin[stop] if stop<len(begin) else len(rank)
 # No calibration/evaluation rows in moments or targets.
 norm=[];demean=[]
 H=np.zeros((n,end))
 for r in range(n):H[r,begin[r]:begin[r+1]]=1/(begin[r+1]-begin[r])
 w=t(H.sum(0)/n)
 M=t(H);r=torch.as_tensor(rank[:end],device='cuda',dtype=torch.long)
 cols=[]
 for u in features:
  v=t(u[:last]);mu=v[:end].mean(0)
  sd=v[:end].std(0,unbiased=False).clamp_min(1.e-8)
  cols.append((v-mu)/sd/np.sqrt(u.shape[1]))
 X=torch.column_stack(cols)
 z=torch.column_stack([X[:end],t(y[:end])])
 z=z-(M@z)[r];A=z[:,:X.shape[1]];B=z[:,X.shape[1]:]
 assert A.shape[1]==X.shape[1] and B.shape[1]==y.shape[1]
 Q=A.T*w;lhs=Q@A;rhs=Q@B
 T=torch.eye(lhs.shape[0],device='cuda',dtype=lhs.dtype)
 beta=torch.stack([torch.linalg.solve(lhs+u*T,rhs) for u in alphas])
 residual=y[:last,None,:]-(X@beta).transpose(0,1).cpu().numpy()
 return residual
def errors(c,begin,rank,ix,label):
 ref=np.zeros((len(begin),)+c.shape[1:])
 for i in np.unique(rank[ix]):
  assert i>0
  start=begin[i]-(48 if label=='previous' else 0)
  ref[i]=c[start:start+48].mean(0)
 return c[ix]-ref[rank[ix]]
def means(z,g):return np.stack([z[g==k].mean(0) for k in np.unique(g)])
def main(card):
 lock=(R/f'fit{card}.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 dest=R/f'pred{card}.npz'
 if dest.exists():return
 a,begin,rank=arrays()
 y=a['Y'];s=a['i'];rows=[];out={}
 for m,f in models(card,a):
  folds=[]
  for n in (13,18,23):
   c=fit(prefix(f,m,n,card),y,begin,rank,n,n+5)
   ix=(rank>=n)&(rank<n+5)&(s>=48)
   ii=np.flatnonzero(ix);e=errors(c,begin,rank,ii,'previous')
   folds.append(means(abs(e),rank[ix]))
  loss=np.concatenate(folds).mean(0);best=loss.argmin(0)
  c=fit(f,y,begin,rank,28,75)
  assert np.isfinite(c).all()
  out[m]=c[:,best,np.arange(3)];out[m+'_same']=c[:,2]
  for j,u in enumerate(alphas):rows.append([m,u,*loss[j],*(best==j).astype(int)])
  print(card,m,best,flush=True)
 tmp=R/f'.tmp{card}.npz'
 np.savez(tmp,**out);tmp.replace(dest)
 table(f'cv{card}',rows,'method penalty T N P select_T select_N select_P')
if __name__=='__main__':main(int(sys.argv[1]))

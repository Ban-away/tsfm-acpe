"""Early-only forward tuning of adjacent differences. Fixed quadratic component in each fold."""
from embed41 import history,torch
from sample41 import *
import base40 as o
torch.set_num_threads(1)
alphas=[1.e-5,1.e-4,1.e-3,.01,.1,1.]
def prep(d,n):
 rank=d['rank'];last=d['first'][n];z=dict(d);z['p']=(rank>=n).astype(int)
 return d['Y']-d['base']@o.old.solve(z,d['base'],d['Y'])
def stat(h):
 u=h-h[:,-1:]
 return np.column_stack([u.reshape(len(u),4,16,-1).mean(2).reshape(len(u),-1),u[:,0],u[:,-4:].mean(1),u[:,-8:].mean(1),u[:,-30:].mean(1),np.std(u,axis=1),np.ptp(u,axis=1),abs(np.diff(u,axis=1)).mean(1)])
def features(card):
 h,f=history();q=stat(h);z=stat(f[:,:,None])
 if card==0:
  yield 'stats3',[q]
  yield 'stats4',[q,z]
 old=np.load(f'runs/s21_codex/enc{card}.npz')['b']
 cache=np.load(R/f'emb{card}.npz')
 for k in ['native','direct','inside','outside','shuffle','half','double']:
  if card and k in ['half','double']:continue
  v=old if k=='native' else cache[k]
  yield k,[v]
  if k in ['native','direct','inside']:yield 'plus_'+k,[q,z,v]
def fit(d,x,c,n,final=False):
 rank=d['rank'];u=d['first'][n];end=len(rank) if final else d['first'][n+5]
 s=np.flatnonzero((rank<n)&(d['i']>0))
 assert s.max()<u and (rank[s-1]==rank[s]).all()
 X=np.column_stack([a[:end].astype(float) for a in x])
 scale=X[:u].std(0).clip(1.e-8)*np.repeat(np.sqrt([a.shape[1] for a in x]),[a.shape[1] for a in x])
 X-=X[:u].mean(0);X/=scale
 t=lambda v:torch.as_tensor(v,dtype=torch.float64,device='cuda')
 w=1/np.sqrt(n*np.bincount(rank[s])[rank[s]])[:,None]
 dx=t((X[s]-X[s-1])*w);dc=t((c[s]-c[s-1])*w)
 lhs=dx.T@dx;rhs=dx.T@dc;I=torch.eye(len(lhs),device='cuda',dtype=lhs.dtype)
 beta=torch.stack([torch.linalg.solve(lhs+a*I,rhs) for a in alphas])
 start=0 if final else u
 corr=(t(X[start:])@beta).transpose(0,1).cpu().numpy()
 return np.concatenate([c[start:end,None,:],c[start:end,None,:]-corr],axis=1),beta.cpu().numpy()/scale[None,:,None]
def main(card):
 assert card in (0,1) and torch.cuda.device_count()==1
 lock=open(R/f'fit{card}.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 dest=R/f'fit{card}.npz'
 if dest.exists():return
 d=o.data();start=d['first'];rank=d['rank'];c={n:prep(d,n) for n in [13,18,23,28]}
 assert np.allclose(c[28],d['c'])
 out={};rows=[];tuning=[]
 for name,x in features(card):
  folds=[]
  for n in (13,18,23):
   r,_=fit(d,x,c[n],n)
   i=start[n];j=start[n+5]
   sel=np.flatnonzero(d['i'][i:j]>=49)
   assert rank[i+sel].min()==n and rank[i+sel].max()==n+4
   dif=abs(r[sel]-r[sel-1])
   folds.extend([dif[rank[i+sel]==k].mean(0) for k in range(n,n+5)])
  loss=np.stack(folds).mean(0);assert np.isfinite(loss).all()
  for j,p in enumerate([0,*alphas]):tuning.append([name,p,*loss[j]])
  r,beta=fit(d,x,c[28],28,True)
  for tag,k in [('chosen',0),('forced',1)]:
   ix=k+np.argmin(loss[k:],axis=0)
   out[tag+'_'+name]=r[:,ix,np.arange(3)]
   bank=np.concatenate([np.zeros_like(beta[:1]),beta],0)
   out['beta_'+tag+'_'+name]=np.column_stack([bank[v,:,l] for l,v in enumerate(ix)])
   rows.append([name,tag,*np.array([0,*alphas])[ix],*loss[ix,np.arange(3)]])
  print(card,name,rows[-2][2:5],flush=True)
 tmp=R/f'.fit{card}.npz';np.savez(tmp,**out);tmp.replace(dest)
 save(f'fit{card}',rows,'method selection T_penalty N_penalty P_penalty T N P')
 save(f'grid{card}',tuning,'method penalty T N P')
 print('done',flush=True)
if __name__=='__main__':main(int(sys.argv[1]))

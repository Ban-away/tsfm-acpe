"""Hold low-order operating-point fit fixed while fitting residual dynamics."""
from estimate38 import *
import hashlib
labels=['linear','quadratic','vlinear','vquadratic']
def statics(a,delta=0.):
 lin,q,_=stats(a['h'],a['Z'])
 v=a['guide'][:,-30:].mean(1)+delta
 return [lin,q,np.c_[lin,v],np.c_[q,v,v*v,v[:,None]*lin]]
def init(a,begin,rank,n):
 end=begin[n]
 idx=np.arange(end)
 groups=rank[:end]
 mu=lambda x: np.vstack([x[begin[j]:begin[j+1]].mean(0) for j in range(n)])
 w=1/np.bincount(groups)[groups]/n
 y=a['Y'];res=[];coef=[]
 for u in statics(a):
  x=u[:end]-mu(u)[groups];z=y[:end]-mu(y)[groups]
  A=x.T*w
  b=np.linalg.solve(A@x,A@z)
  res.append(y-u@b);coef.append(b)
 return np.column_stack(res),coef
def run(card):
 lock=(R/f'separate{card}.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 dest=R/f'add{card}.npz'
 if dest.exists():return
 a,begin,rank=arrays();y=a['Y'];s=a['i'];out={};rows=[]
 ys={n:init(a,begin,rank,n)[0] for n in (13,18,23,28)}
 _,_,dyn=stats(a['h'],a['Z'])
 pre=np.load(f'runs/s21_codex/enc{card}.npz')['b']
 cache=np.load(R/f'enc{card}.npz')
 for model in (['none','history'] if card==0 else [])+['native','middle','isolated','outside','combo','swap']:
  tail=[] if model=='history' or model=='none' else [pre] if model in ('native','combo') else [cache[model]] if model in ('middle','outside','swap') else [cache['middle']-pre]
  feat=[dyn[:,9:],*tail] if model in ['history','combo'] else tail
  scores=[];last=None
  for n in (13,18,23,28):
   end=begin[n+5] if n<28 else len(s)
   b=ys[n][:end,None,:]
   both=np.concatenate([b,fit(prefix(feat,model,n,card),ys[n],begin,rank,n,n+5 if n<28 else 75)],axis=1) if feat else b
   if n==28:
    last=both;break
   ix=np.flatnonzero((rank>=n)&(rank<n+5)&(s>=48))
   diff=errors(both,begin,rank,ix,'previous')
   scores.append(means(abs(diff),rank[ix]))
  cv=np.concatenate(scores).mean(0)
  sel=cv.argmin(0);opt=cv[sel,np.arange(12)]
  chosen=last[:,sel,np.arange(12)]
  for j,key in enumerate(labels):
   k=slice(3*j,3*j+3)
   rows.append([key,model,*sel[k],*opt[k],*cv[0,k]])
   out[key+'_'+model]=chosen[:,k]
   if model!='none':out[key+'_'+model+'_on']=last[:,1+cv[1:].argmin(0),np.arange(12)][:,k]
  print(model,sel,flush=True)
 np.savez(dest,**out)
 table(f'addcv{card}',rows,'base branch T_index N_index P_index T N P T_plain N_plain P_plain')
if __name__=='__main__':run(int(sys.argv[1]))

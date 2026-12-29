"""Read out small interventions independently. All candidates use the same folds."""
from fit41 import *
def main(card):
 lock=open(R/f'iso{card}.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (D/f'iso{card}.csv').exists():return
 d=o.data();start=d['first'];g=d['rank'];ref=np.load(f'runs/s21_codex/enc{card}.npz')['b'].astype(float);a=np.load(R/f'emb{card}.npz')
 base=stat(d['h']);cs={n:prep(d,n) for n in (13,18,23,28)}
 ix=d['ix'][d['p'][d['ix']]==2];move=d['move'][ix]|d['move'][ix-1]
 gg=g[ix];output=[];detail=[];allres={}
 def rms(x):return np.sqrt(np.mean(x*x))
 for name in ['plain','inside','outside','direct','shuffle']:
  branch=None if name=='plain' else a[name].astype(float)-ref
  ratio=0 if branch is None else rms(branch[ix]-branch[ix-1])/rms(ref[ix]-ref[ix-1])
  # Ridge Schur complement. Solve one high-dimensional block for each branch penalty.
  t=lambda x:torch.as_tensor(x,dtype=torch.float64,device='cuda')
  candidates=[(p,0) for p in alphas] if branch is None else [(p,q) for q in alphas for p in alphas]
  scores=[]
  for n in (13,18,23,28):
   z=cs[n];i=np.flatnonzero((g<n)&(d['i']>0));end=start[n];w=t(1/np.sqrt(n*np.bincount(g[i])[g[i]])[:,None])
   test=np.flatnonzero((g>=n)&(g<(n+5 if n<28 else 75))&(d['i']>=49))
   def X(b):
    # Centering cancels in the difference
    scale=b[:end].std(0).clip(1.e-8)*np.sqrt(b.shape[1])
    return t((b[i]-b[i-1])/scale)*w,t((b[test]-b[test-1])/scale)
   x,x0=X(base);y=t(z[i]-z[i-1])*w;y0=t(z[test]-z[test-1])
   A=x.T@x;B=x.T@y
   I=t(np.eye(len(A)))
   if branch is not None:
    h,h0=X(branch);C=h.T@h;H=h.T@x;K=h.T@y;J=t(np.eye(len(C)))
   ans=[]
   for q in ([0.] if branch is None else alphas):
    if q:
     v=torch.linalg.solve(C+q*J,torch.cat([H,K],1))
     L,M=v[:,:len(A)],v[:,len(A):]
     U,V=A-H.T@L,B-H.T@M
    else:U,V=A,B
    for p in alphas:
     b=torch.linalg.solve(U+p*I,V);r=y0-x0@b
     if q:r=r-h0@(M-L@b)
     ans.append(abs(r))
   vals=torch.stack(ans,1).cpu().numpy()
   if n<28:
    scores.extend([vals[g[test]==k].mean(0) for k in range(n,n+5)])
    continue
   avg=np.mean(scores,0)
   sel=avg.argmin(0);chosen=vals[:,sel,np.arange(3)]
   if name=='plain':
    best=avg[sel,np.arange(3)]
    v0=chosen
    if card==0:
     direct=np.load(R/'fit0.npz')['chosen_stats3']
     assert np.max(abs(v0-abs(direct[test]-direct[test-1])))<1e-6
   opt=avg[sel,np.arange(3)]<best
   for ch,tag in enumerate('TNP'):
    p,q=candidates[sel[ch]]
    detail.append([name,tag,ratio,p,q,avg[sel[ch],ch],best[ch],int(opt[ch])])
   for method,V in [('forced',chosen),('optional',np.where(opt,chosen,v0))]:
    a0=V[g[test]>=45];assert np.array_equal(test[g[test]>=45],ix)
    for subset,j in [('all',np.ones(len(ix),bool)),('moving',move)]:
     err=np.column_stack([o.by(row[j],gg[j]) for row in a0.T])
     allres[name,method,subset]=err;output.append([name,method,subset,*err.mean(0)])
  print(card,name,ratio,flush=True)
 rows=[];rng=np.random.default_rng(4110)
 for (name,h,j),v in allres.items():
  if name!='inside':continue
  n=len(v);boot=((rng.integers(0,n,size=(5000,10,1))+np.arange(3))%n).reshape(5000,30)[:,:n]
  for k in ['plain','direct','shuffle','outside']:
   b=v-allres[k,h,j];l,u=np.quantile(b[boot].mean(1),[.025,.975],axis=0)
   for i,tag in enumerate('TNP'):rows.append([h,j,k,tag,b[:,i].mean(),l[i],u[i],sum(b[:,i]<0)])
 save(f'iso{card}',output,'branch mode subset T N P')
 save(f'choices{card}',detail,'branch metric ratio alpha beta CV baseline use')
 save(f'iso_pairs{card}',rows,'mode subset other metric diff lower upper improved')
if __name__=='__main__':main(int(sys.argv[1]))

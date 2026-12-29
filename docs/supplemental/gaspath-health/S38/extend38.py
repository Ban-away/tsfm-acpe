import estimate38 as e
from estimate38 import R,D,arrays,models,errors,means,table,np,pd,sys,fcntl
def main(card):
 lock=(R/f'extend{card}.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 dest=R/f'extend{card}.npz'
 if dest.exists():return
 a,begin,rank=arrays()
 y=a['Y'];s=a['i'];rows=[];out={}
 old=pd.read_csv(D/f'cv{card}.csv')
 cache=np.load(R/f'pred{card}.npz')
 e.alphas=[1e-8,1e-7,1e-6,1e-5]
 for m,f in models(card,a):
  folds=[]
  for n in (13,18,23):
   c=e.fit(e.prefix(f,m,n,card),y,begin,rank,n,n+5)
   ix=(rank>=n)&(rank<n+5)&(s>=48)
   diff=errors(c,begin,rank,np.flatnonzero(ix),'previous')
   folds.append(means(abs(diff),rank[ix]))
  scores=np.concatenate(folds).mean(0)
  b=old[old.method==m]
  loss=np.vstack([scores,b[['T','N','P']].values])
  best=loss.argmin(0)
  out[m]=cache[m]
  if (best<4).any():
   c=e.fit(f,y,begin,rank,28,75)
   assert np.isfinite(c).all()
   for k,num in enumerate(best):
    if num<4:out[m][:,k]=c[:,num,k]
  for j,u in enumerate(e.alphas+list(b.penalty)):rows.append([m,u,*loss[j],*(best==j).astype(int)])
  print(card,m,best,flush=True)
 np.savez(dest,**out)
 table(f'grid{card}',rows,'method penalty T N P select_T select_N select_P')
if __name__=='__main__':main(int(sys.argv[1]))

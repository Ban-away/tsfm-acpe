"""Verify the S45 physical map and build group-held-out S46 training inputs once."""
from common47 import *
from split45 import apply,estimate
def main():
 lk=lock('check')
 if (D/'sanity.csv').exists():assert_ready();return
 d=sample('original');o=sample('other')
 t=d['t'];p=d['p'];g=d['g'];fold=d['folds']
 assert ((t+800)%1800==0).all() and ((o['t']+800)%1800==900).all()
 assert np.diff(np.sort(np.r_[t,o['t']])).min()>=800
 assert set(g[p==2])==set(o['g'][o['p']==2])
 assert not set(g[p<=1]) & set(o['g']) and not set(g[p==1])&set(g[p==0]) and not set(g[p<2])&set(g[p>=2])
 assert t[p==0].max()+800<=t[p==1].min() and t[p==1].max()+800<=min(o['t'].min(),t[p>=2].min())
 a=dict(np.load('runs/s36_codex/bench.npz'))
 m=np.load('runs/s45_codex/path.npz')
 Y=np.load('runs/s44_codex/basis.npz')['Y']
 i0=np.flatnonzero(p==0)
 assert len(i0)==8719 and len(np.unique(g[i0]))==27
 assert len(a['p'])==len(Y)
 rows=[];seen=np.zeros(len(p),int)
 for k in range(5):
  test=np.flatnonzero(fold==k);train=i0 if k==4 else np.flatnonzero((p==0)&(fold!=k))
  assert not set(g[train])&set(g[test])
  old=np.flatnonzero((a['p']==0)&~np.isin(a['g'],np.unique(a['g'][a['p']==0])[k::4])) if k<4 else np.flatnonzero(a['p']==0)
  assert not set(a['g'][old])&set(g[test])
  knots=np.quantile(a['c'][old,0],[.2,.4,.6,.8])
  coef=estimate(a,Y,old,knots)
  err=max(abs(m['K'][k]-knots).max(),abs(m['B'][k]-coef).max());assert err<1e-8
  sel=test[::max(len(test)//120,1)]
  same=abs(apply(d,sel,knots,coef)-d['driver'][sel]).max()
  z={s:d[s][sel].copy() for s in ['x','c']};z['x'][:,320:,1:]=7.e4
  xp=apply(z,np.arange(len(sel)),knots,coef)
  assert abs(xp-apply(d,sel,knots,coef)).max()<1.e-7
  z['x'][:,416:,0]+=123.
  future=abs(xp[:,:416]-apply(z,np.arange(len(sel)),knots,coef)[:,:416]).max()
  assert same<.001 and future<1.e-7
  seen[test]+=1
  rows.append([k,len(train),len(test),len(set(g[train])),len(set(g[test])),len(old),err,same,future,0])
  if k<4:
   # Do not train the learner on maps that saw the held-out groups.
   w=np.empty((len(train),800,3),'f')
   for j in range(0,len(train),192):
    r=train[j:j+192];w[j:j+len(r)]=apply(d,r,knots,coef)
   save('fold'+str(k),train=train,test=test,history=d['x'][train,:320,1:]-w[:,:320],target=(d['x'][train,320:,1:]-w[:,320:]).reshape(len(train),30,16,3).mean(2))
  print(k,len(train),len(test),err,same,flush=True)
 assert np.all(seen==1)
 save('foldindex',protocol=sig(D/'protocol.md'),train=i0)
 write('sanity',rows,'fold train_windows predict_windows train_groups predict_groups map_windows map_error path_error future_error intersection')
if __name__=='__main__':main()

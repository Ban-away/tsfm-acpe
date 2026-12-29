"""Evaluate only after locking the architecture and calibration rule."""
from base43 import *
from score42 import watch
MODES='dual post direct response boundary uniform role native'.split()
def collect():
 a=dict(np.load(R/'baselines.npz'))
 a.update({k:v[None] for k,v in np.load(R/'linear.npz').items()})
 runs=[];att=[]
 for mode in MODES:
  result=[]
  for seed in range(420,425):
   with np.load(R/f'{mode}_{seed}.npz') as c:
    t=c['train'];assert t[:,2].sum()==1 and t[t[:,1].argmin(),2]==1
    assert c['zero']<1e-4 and c['init']<1e-4 and np.isfinite(c['y']).all()
    for epoch,value,selected in t:runs.append([mode,seed,epoch,value,selected,int(c['params']),float(c['init']),float(c['zero'])])
    result.append(c['y'])
    for i,name in enumerate('TNP'):
     for j in range(3):
      for k,bank in enumerate(['response','boundary']):
       if (mode=='response' and k==1) or (mode=='boundary' and k==0):continue
       att.append([mode,seed,name,j+1,bank,*c['attention'][i,j,k]])
  a[mode]=np.stack(result)
 table('train',runs,'method seed epoch validation selected parameters initial_error zero_error')
 table('weights',att,'method seed channel patch bank lag10 lag60 lag120 lag240 lag480')
 return a
def report(d,a):
 p=d['p'];g=d['g'];y=d['y'];case=d['case'];pos=d['pos'];test=p==2
 errors={k:abs(z-y) for k,z in a.items()}
 rng=np.random.default_rng(430100)
 rows=[];seeds=[];pairs=[];angles=[]
 metrics='T N P T1 T3 T6 N1 N3 N6 P1 P3 P6'
 for group,idx in [('cal',p==1),('all',test),('other',test&~case),('moving',test&d['move']),('quiet',test&~d['move']),('disjoint',test&(pos%28==15)),('extra',p==3)]:
  G=g[idx];n=len(set(G));mat={}
  boot=((rng.integers(n,size=(5000,(n+2)//3,1))+np.arange(3))%n).reshape(5000,-1)[:,:n]
  for k,loss in errors.items():
   v=np.stack([mean(r[idx],G) for r in loss])
   if group=='all':
    for seed,r in enumerate(v):seeds.append([k,420+seed if len(v)>1 else 0,*r.mean((0,1))])
   b=v.mean(0)
   mat[k]=np.c_[b.mean(1),b[:,:,0],b[:,:,1],b[:,:,2]]
   rows.append([group,k,len(v),len(G),n,*mat[k].mean(0)])
  if group in ('extra','cal'):continue
  for k in mat:
   if k=='dual':continue
   t=mat['dual']-mat[k];lo,hi=np.quantile(t[boot].mean(1),[.025,.975],axis=0)
   for j,m in enumerate(metrics.split()):
    pairs.append([group,k,m,n,t[:,j].mean(),lo[j],hi[j],sum(t[:,j]<0),sum(t[:,j]>0)])
 for k,v in errors.items():
  if k=='dual':continue
  dif=errors['dual'].mean((0,2))-v.mean((0,2));samples=[]
  for j in range(28):
   q=test&(pos%28==j)
   assert len(set(g[q]))==30 and np.all(np.diff(pos[q])[np.diff(g[q])==0]>=28)
   samples.append(mean(dif[q],g[q]).mean(0))
  for j,c in enumerate('TNP'):
   r=np.asarray(samples)[:,j]
   angles.append([k,c,r.min(),np.median(r),r.max(),sum(r<0)])
 table('errors',rows,'subset method fits positions groups '+metrics)
 table('seeds',seeds,'method seed T N P')
 table('paired',pairs,'subset other metric groups effect lower upper improved worse')
 table('phase',angles,'other channel minimum median maximum improved')
def add_gain(d,a):
 # Apply the same diagnostic transfer, never use predicted values to alter the measurement/reference.
 H=pd.read_csv('reports/s42_codex/transfer.csv')[['T','N','P']].values.reshape(3,3,3)
 av=d['x'][:,-3:].mean(1)
 shift=np.einsum('hij,nj->nhi',H-np.eye(3),av)
 for k in ['s42','dual','post','direct','history','add_linear','lag_mlp']:
  a[k+'_gain']=a[k]+shift
def hold(d,a):
 g=d['g'];p=d['p'];y=d['y'];case=d['case'];test=p==2
 L,f,held,cost=watch(d)
 assert abs(L-[2.351689294,2.446741389]).max()<1.e-7
 first=f&np.r_[True,(np.diff(g)!=0)|~f[:-1]]
 subset={'all':test&f,'other':test&f&~case,'first':test&first,'first_other':test&first&~case,'extra':(p==3)&f,'extra_first':(p==3)&first}
 assert sum(subset['all'])==399 and sum(subset['first'])==26 and sum(subset['first_other'])==24
 truth=held(y)
 support=[];cases=[];stats=[];seeds=[]
 for name,q in subset.items():support.append([name,q.sum(),len(set(g[q])),*truth[q].sum(0)])
 for key,yhat in a.items():
  got=np.stack([held(v) for v in yhat]);loss=abs(yhat-y).mean(0)
  stats.append([key,*mean(loss[test],g[test]).mean((0,1))])
  for tag,q in subset.items():
   if not q.any():continue
   for j,hr in enumerate([1,3,6]):
    r=got[:,q,j];t=truth[q,j];err=(r!=t).mean(0)
    cases.append([tag,hr,key,len(r),q.sum(),len(set(g[q])),t.sum(),(~t).sum(),(~r&t).sum(1).mean(),(r&~t).sum(1).mean(),err.mean(),mean(err,g[q]).mean()])
    if tag=='first' and hr==6 and len(r)>1:
     for s,v in enumerate(r):seeds.append([key,s+420,len(t),sum(t),sum(~v&t),sum(v&~t),np.mean(t!=v)])
 table('support',support,'subset points groups sustained1 sustained3 sustained6')
 table('persistence',cases,'subset hour method fits points groups sustained ended missed false_hold wrong equal')
 table('level',stats,'method T N P')
 table('first',seeds,'method seed points sustained missed false_hold wrong')
if __name__=='__main__':
 d=data();a=collect();report(d,a);add_gain(d,a);hold(d,a);print('complete',len(a))

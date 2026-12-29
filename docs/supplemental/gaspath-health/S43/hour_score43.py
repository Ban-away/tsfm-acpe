"""Frozen test comparisons between hour-specific and block-specific corrections."""
from base43 import *
from score42 import watch
ALL='pre after flat reverse static no_fcast no_u no_model'.split()
def gather(d):
 a=dict(np.load(R/'baselines.npz'))
 a.update({k:np.load(R/'linear.npz')[k][None] for k in ['history','lag_all','recent']})
 o=a['orig'];x=d['x'];recent=x[:,-3:].mean(1)[:,None];g=d['g'];test=d['p']==2
 a['half']=recent+.5*(o-recent)
 a['dual']=np.stack([np.load(R/f'dual_{sd}.npz')['y'] for sd in range(420,425)])
 curves=[];mix=[];sizes=[]
 for mode in ALL:
  z=[]
  for sd in range(420,425):
   with np.load(R/f'hour_{mode}_{sd}.npz') as f:
    t=f['curve'];assert t[:,2].sum()==1 and t[t[:,1].argmin(),2]==1
    rate=f['rate']
    if mode=='static' and len(rate)==80:
     # The static head broadcast one identical coefficient matrix over each inference batch.
     assert np.max(abs(rate-rate[0]))<1e-6
     rate=np.broadcast_to(rate[:1],f['y'].shape)
    assert np.allclose(f['y'],recent+rate*(o[0]-recent)+f['corr'],rtol=1e-5,atol=1e-5)
    assert np.all(rate>=0) and np.all(rate<=1)
    curves.extend([[mode,sd,*b] for b in t])
    z.append(f['y'])
    if mode=='pre':
     for j,c in enumerate('TNP'):
      for i,h in enumerate((1,3,6)):
       m=mean(rate[test,i,j],g[test]).mean()
       m1=mean(abs(f['corr'][test,i,j]),g[test]).mean()
       mix.append([mode,sd,c,h,m,m1])
  a[mode]=np.stack(z)
 table('hour_fit',curves,'method seed epoch validation selected')
 table('hour_mix',mix,'method seed channel hour average_gain correction_mae')
 return a
def main():
 d=data();a=gather(d);g=d['g'];p=d['p'];y=d['y'];test=p==2;pos=d['pos']
 metrics='T N P T1 T3 T6 N1 N3 N6 P1 P3 P6';rng=np.random.default_rng(4312)
 base=d['x'][:,-3:].mean(1)
 A=pd.read_csv('reports/s42_codex/transfer.csv')[['T','N','P']].values.reshape(3,3,3)
 correction=np.einsum('hij,nj->nhi',A-np.eye(3),base)
 for tag in ['pre','static','dual','s42']:a[tag+'_gain']=a[tag]+correction
 loss={k:abs(v-y) for k,v in a.items()}
 rows=[];pairs=[];seeds=[];phase=[]
 for label,q in [('cal',p==1),('all',test),('moving',test&d['move']),('quiet',test&~d['move']),('other',test&~d['case']),('extra',p==3),('disjoint',test&(pos%28==15))]:
  G=g[q];n=len(set(G));mat={}
  boot=((rng.integers(n,size=(5000,(n+2)//3,1))+np.arange(3))%n).reshape(5000,-1)[:,:n]
  for key,v in loss.items():
   b=np.stack([mean(r[q],G) for r in v])
   if label=='all':
    for j,r in enumerate(b):seeds.append([key,420+j if len(v)>1 else 0,*r.mean((0,1))])
   r=b.mean(0);mat[key]=np.c_[r.mean(1),r[:,:,0],r[:,:,1],r[:,:,2]]
   rows.append([label,key,len(v),sum(q),n,*mat[key].mean(0)])
  if label in ['cal','extra']:continue
  for k,b in mat.items():
   if k=='pre':continue
   t=mat['pre']-b;lo,hi=np.quantile(t[boot].mean(1),[.025,.975],axis=0)
   for j,var in enumerate(metrics.split()):
    pairs.append([label,k,var,n,t[:,j].mean(),lo[j],hi[j],sum(t[:,j]<0),sum(t[:,j]>0)])
 for name in ['orig','s42','static','after','no_model','dual','scale','flat','reverse','no_u','lag_mlp','add_mlp']:
  z=loss['pre'].mean((0,2))-loss[name].mean((0,2));val=[]
  for i in range(28):
   q=test&(pos%28==i)
   assert len(set(g[q]))==30
   val.append(mean(z[q],g[q]).mean(0))
  for j,c in enumerate('TNP'):
   m=np.array(val)[:,j]
   phase.append([name,c,m.min(),np.median(m),m.max(),sum(m<0)])
 table('hour_mae',rows,'subset method fits points groups '+metrics)
 table('hour_pairs',pairs,'subset other metric groups effect lower upper improved worse')
 table('hour_seeds',seeds,'method seed T N P')
 table('hour_phase',phase,'other channel minimum median maximum improved')
 l,f,h,_=watch(d);first=f&np.r_[True,(np.diff(g)!=0)|~f[:-1]];truth=h(y)
 obs=np.load(R/'observed.npz')['future']
 x=d['x'][:,:,[0,2]]
 sg=np.sign(x[:,-3:].mean(1))*((abs(x[:,-3:].mean(1))>l)&(x[:,-6:-3].mean(1)*np.sign(x[:,-3:].mean(1))>l))
 cont=(np.min(obs[:,:,[0,2]]*sg[:,None,:],axis=1)>l).any(1)
 assert sum(first&test&cont)==3
 results=[]
 for key,out in a.items():
  dec=np.stack([h(z)[:,-1] for z in out])
  for label,m in [('all',test&f),('other',test&f&~d['case']),('first',test&first),('first_other',test&first&~d['case']),('extra',(p==3)&f)]:
   b=dec[:,m];z=truth[m,-1];miss=~b&z;err=b!=z
   results.append([label,key,sum(m),sum(z),sum(cont&m),miss.sum(1).mean(),(b&~z).sum(1).mean(),err.mean(),(~b&cont[m]).sum(1).mean(),sum(miss.all(0))])
 table('hour_hold',results,'subset method points held continuous missed false_hold wrong missed_continuous missed_every')
if __name__=='__main__':main()

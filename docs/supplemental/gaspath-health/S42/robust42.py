"""Re-use locked forecasts. Count correlated observations separately from spell onsets."""
from finish42 import *
def models(d):
 a,_,_=extended()
 a['linear']=linear(a,d)
 logs=[]
 for k in ['pre_self','pre_postself','pre_link','pre_fixed','pre_output','single_self']:
  outs=[]
  for seed in range(420,425):
   with np.load(R/f'rel_{k}_{seed}.npz') as b:
    z=b['train'];assert list(z[:,0])==[1,2,4,8,12] and z[:,2].sum()==1 and z[z[:,1].argmin(),2]==1
    assert b['err']<.001 and np.isfinite(b['y']).all()
    logs.extend([[k,seed,*v,float(b['err'])] for v in z])
    outs.append(b['y'])
  a[k]=np.stack(outs)
 table('replica',logs,'method seed epoch score chosen initial_error')
 return {k:a[k] for k in 'recent1 recent3 ewma ridge_full ridge_diff gru mlp native separate linear pre_self pre_postself pre_link pre_fixed pre_output single_self'.split()}
def main():
 d=data();a=models(d);p=d['p'];g=d['g'];case=d['case'];test=p==2;mv=d['move'];pos=d['pos'];y=d['y']
 assert sum(test&case)==290 and np.array_equal(case,np.isin(g,np.unique(g[case])))
 methods=['native','ewma','linear','ridge_diff','pre_link','pre_postself','pre_fixed','pre_output','single_self']
 metrics='T N P T1 T3 T6 N1 N3 N6 P1 P3 P6'
 errors={k:abs(v-y) for k,v in a.items()}
 results=[];seeds=[];pairs=[];angles=[];rng=np.random.default_rng(4251)
 for subset,q in [('all',test),('other',test&~case),('moving',test&mv),('quiet',test&~mv),('disjoint',test&(pos%28==15)),('cal',p==1)]:
  G=g[q];n=len(np.unique(G));arr={}
  boot=((rng.integers(0,n,size=(5000,(n+2)//3,1))+np.arange(3))%n).reshape(5000,-1)[:,:n]
  for name,z in errors.items():
   v=np.stack([mean(b[q],G) for b in z])
   if subset=='all':
    for i,e in enumerate(v):seeds.append([name,420+i if len(z)>1 else 0,*e.mean((0,1))])
   b=v.mean(0);arr[name]=np.column_stack([b.mean(1),b[:,:,0],b[:,:,1],b[:,:,2]])
   results.append([subset,name,len(z),q.sum(),n,*arr[name].mean(0)])
  if subset=='cal':continue
  for name in methods:
   e=arr['pre_self']-arr[name];lo,hi=np.quantile(e[boot].mean(1),[.025,.975],axis=0)
   for i,key in enumerate(metrics.split()):
    pairs.append([subset,name,key,n,e[:,i].mean(),lo[i],hi[i],sum(e[:,i]<0),sum(e[:,i]>0)])
 table('robust',results,'subset method fits points groups '+metrics)
 table('five_seeds',seeds,'method seed T N P')
 table('blocks',pairs,'subset other metric groups effect lower upper improved worse')
 common=[j for j in np.unique(g[test]) if len(set(pos[g==j]%28))==28]
 for k in methods:
  dif=errors['pre_self'].mean(0).mean(1)-errors[k].mean(0).mean(1);values=[];counts=[]
  for i in range(28):
   q=np.isin(g,common)&(pos%28==i)
   assert np.all(np.diff(pos[q])[np.diff(g[q])==0]>=28)
   values.append(mean(dif[q],g[q]).mean(0));counts.append(q.sum())
  for j,c in enumerate('TNP'):
   x=np.array(values)[:,j]
   angles.append([k,c,len(common),min(counts),max(counts),x.min(),np.median(x),x.max(),sum(x<0)])
 table('phase',angles,'other response groups least most minimum median maximum improved')
 L,flag,h,cost=watch(d);s=d['x'][:,:,[0,2]];u=s[:,-6:-3].mean(1);v=s[:,-3:].mean(1)
 on=(np.sign(u)==np.sign(v))&(np.minimum(abs(u),abs(v))>L)
 assert np.array_equal(on.any(1),flag)
 rows=[];support=[]
 for j,name in enumerate(['union','T','P']):
  f=flag if not j else on[:,j-1];sg=np.sign(v)*on
  def call(z):
   if not j:return h(z)
   return z[:,:,(0,2)[j-1]]*sg[:,j-1,None]>L[j-1]
  first=f&np.r_[True,(np.diff(g)!=0)|~f[:-1]]
  truth=call(y);prediction={k:np.stack([call(z) for z in val]) for k,val in a.items()}
  for label,q in [('all',f&test),('other',f&test&~case),('first',first&test),('first_other',first&test&~case),('cal',f&(p==1))]:
   n=int(q.sum());b=np.bincount(g[q]);support.append([name,label,n,(b>0).sum(),b.max(initial=0),*truth[q].sum(0)])
   if not n or label=='cal':continue
   for k,val in prediction.items():
    for t,hour in enumerate([1,3,6]):
     r=truth[q,t];got=val[:,q,t];err=(got!=r).mean(0)
     rows.append([name,label,hour,k,len(val),n,(b>0).sum(),sum(r),sum(~r),(~got&r).sum(1).mean(),(got&~r).sum(1).mean(),err.mean(),mean(err,g[q]).mean()])
 table('support',support,'channel subset observed groups largest stays1 stays3 stays6')
 table('persistence',rows,'channel subset hour method fits points groups sustained ended missed false_hold wrong equal')
 print('verified',len(a),len(common),L)
if __name__=='__main__':main()

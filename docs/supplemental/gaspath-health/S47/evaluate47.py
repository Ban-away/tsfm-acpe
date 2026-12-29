"""Fixed comparison on both clocks. Each physical segment receives the same weight."""
from common47 import *
from score46 import assess
from transfer46 import models
from functools import lru_cache
stats='risk speed pressure temp bg N P T rampN rampP rampT'.split()
more=[m+str(i) for i in range(1,6) for m in stats[:4]]
allnames=stats+more
def columns(r,cal,g):
  e=abs(r).reshape(len(r),5,6,3).mean(2)
  z=np.column_stack([e.mean(1),e.reshape(len(r),-1)]).reshape(len(r),6,3)
  u=np.concatenate([(z/amp).mean(2,keepdims=True),z],axis=2)
  mon,thresholds=assess(r,'mean',cal,g)
  return np.c_[u[:,0],mon,u[:,1:].reshape(len(r),-1)],thresholds
def subsets(d):
 p=d['p'];x=d['x'];cut=d['cut']
 for k,phase in [(2,'late'),(3,'short')]:
  hi=d['active'];A=p==k
  early=np.ptp(x[:,312:416,0].astype(float),1)>cut
  dif=x[:,408:416,0].mean(1)
  net=x[:,792:,0].mean(1)
  for sub,idx in [('all',A),('active',hi),('regular',~hi),('first_active',early),('up96',dif>=60),('down96',dif<=-60),('up480',net>=60),('down480',net<=-60)]:
   if sum(A&idx)>0:yield phase,sub,A&idx
@lru_cache(None)
def weights_for(n):
 ix=np.random.default_rng(4601).integers(n,size=(5000,n))
 return np.stack([np.bincount(a,minlength=n)/n for a in ix])
def precomp():
 for tag in ['original','other']:
  key='base_'+tag
  if (R/(key+'.npz')).exists():continue
  res={}
  for name,r,d in models(tag=='other'):
   if name not in ['parallel_pre','parallel_rand','common','history','driver','fine_pre','slow_pre','joined_pre']:continue
   if tag=='original' and name!='driver':
    card=2 if name in ['common','history'] else int(name=='parallel_rand')
    v=res['driver']-np.load(O/f'read{card}.npz')['allfit_'+name]
    assert abs(v-r).max()<1e-6
    r=v
   res['rand42' if name=='parallel_rand' else name]=r
  save(key,**res)
def errors(families):
 b=[np.load(R/('base_'+tag+'.npz')) for tag in ['original','other']]
 y=np.concatenate([a['driver'] for a in b])
 for name in b[0].files:yield name,np.concatenate([a[name] for a in b])
 for name in ['last','tail']+[k+str(seed) for k in families for seed in seeds if (k,seed)!=('rand',42)]:
  with np.load(R/('head_'+name+'.npz')) as u:
   v=np.concatenate([u[tag] for tag in ['original','other']])
   yield name,y-v
def main(stage):
 assert_ready();lk=lock('eval'+stage)
 precomp()
 if stage=='cache':print('cache ready');return
 families=['rand','tcn','gru']
 a,b=sample('original'),sample('other')
 split=len(a['p'])
 d={k:np.concatenate([a[k],b[k]]) for k in ['g','p']}
 cal=d['p']==1;g=d['g']
 locations={}
 for tag,m,s in [('original',a,0),('other',b,split)]:
  for phase,sub,idx in subsets(m):locations[tag,phase,sub]=s+np.flatnonzero(idx)
 results={};cuts=[];rows=[];pairs=[];refchecks=[];mon=[]
 def measure(name,v):
  for loc,idx in locations.items():
   u=by(v[idx],g[idx]);results[name,*loc]=u
   rows.append([name,*loc,len(idx),len(u),*u.mean(0)])
 def record(name,r):
  assert np.isfinite(r).all()
  v,bounds=columns(r,cal,g)
  cuts.append([name,*bounds]);measure(name,v)
  return v
 sums={k:0 for k in families};avgs={k:0 for k in families}
 for name,r in errors(families):
  v=record(name,r)
  for k in families:
   if name in [k+str(q) for q in seeds]:
    sums[k]=sums[k]+r/3;avgs[k]=avgs[k]+v/3
 for k in families:
  record(k+'_ensemble',sums[k]);measure(k+'_mean',avgs[k])
 for tag in ['original','other']:
  prior=pd.read_csv(OD/(tag+'.csv'))
  for k in ('parallel_pre','rand42','common','history','driver','joined_pre'):
   old='parallel_rand' if k=='rand42' else k;maxerr=0.
   for _,line in prior[prior.method==old].iterrows():
    pred=results[k,tag,line.phase,line.subset].mean(0)
    maxerr=max(maxerr,abs(pred-line[allnames].to_numpy(dtype=float)).max())
   assert maxerr<1.e-8,(k,maxerr)
   refchecks.append([tag,k,maxerr])
 names=list(dict.fromkeys(z[0] for z in results))
 for loc,idx in locations.items():
  v=results['parallel_pre',*loc];n=len(v)
  if n<2:continue
  W=weights_for(n)
  for other in names:
   if other=='parallel_pre':continue
   c=results[other,*loc];delta=v-c
   cols=[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,19,23,27]
   if loc[1]!='late' or loc[2] not in ['all','active']:cols=[0,11]
   ci=np.quantile(W@delta[:,cols],[.025,.975],axis=0)
   for j,i in enumerate(cols):
    ref=c[:,i].mean();val=v[:,i].mean()
    gain=1.-val/ref if i in (0,1,2,3,11,12,13,14,15,19,23,27) and ref>0 else 0.
    pairs.append([*loc,other,allnames[i],n,sum(delta[:,i]<0),val,ref,gain,delta[:,i].mean(),*ci[:,j]])
   if loc[1]=='late' and loc[2] in ('all','active'):
    mon.append([*loc,other,v[:,4].mean(),c[:,4].mean(),*delta[:,4:11].mean(0)])
 write('metrics',rows,'method sample phase subset windows groups '+' '.join(allnames))
 write('limits',cuts,'method N P T joint boundN boundP boundT calibration')
 write('reproduction',refchecks,'sample method max_error')
 write('contrast',pairs,'sample phase subset control metric groups lower candidate baseline relative_reduction delta lo hi')
 write('monitor',mon,'sample phase subset control candidate_bg baseline_bg delta_bg dN dP dT drampN drampP drampT')
 print('methods',len(names),'summaries',len(rows),'contrasts',len(pairs),flush=True)
if __name__=='__main__':main(sys.argv[1])

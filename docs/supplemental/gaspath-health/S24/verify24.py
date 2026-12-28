"""Audit stored cohorts, prefix-only scaling, cached baseline and time-series replays."""
from monitor24 import *
from split24 import build,section,S
def check():
 guard=lock('verify')
 old=Path('reports/s23_codex')
 def table(d,name):return pd.read_csv(d/(name+'.csv'))
 rows=[];a=arrays()
 for name,h in [('main',32),('main',96),('stream',96),('actual',96)]:
  tag=name+str(h);d=dict(np.load(R/(tag+'.npz')))
  t=np.load(O/'actual.npz')['t'] if name=='actual' else a['t'][select(a,h,name=='stream')]
  g,f,p=d['g'],d['f'],d['p']
  assert len(t)==len(g) and np.all(np.diff(t)>=64+h),tag
  assert sum(len(set(g[f==s])) for s in range(3))==len(set(g)),tag
  assert (np.diff(f)>=0).all() and set(f)=={0,1,2}
  e=np.delete(unpack(d['y'])-unpack(d['triple']),2,axis=2)
  u=scale_power(p,f,g,e);pq=p.copy();eq=e.copy();eq[f>0]+=100
  pq[f>0,80:]+=100
  diff=np.max(abs(scale_power(pq,f,g,eq)[:,0]-u[:,0]))
  assert diff<1e-10
  shift=np.arange(e.shape[1])[None,:,None]
  assert np.allclose(transform(e[:,:,2:]+shift)[1],transform(e[:,:,2:])[1])
  bg=table(D,tag+'_bg');sim=table(D,tag+'_sim')
  if name=='actual':
   prev=table(old,'actual_alerts').rename(columns={'cohort':'part'})
   inject=table(old,'actual_challenge');inject['amplitude']=2
  else:
   prev=table(old,'background').query("seconds==@h and scheme==@name").rename(columns={'group':'part','any':'confirmation'})
   inject=table(old,'challenge').query("seconds==@h and scheme==@name")
  prev['part']=prev['part'].replace({'all':'late'})
  df=bg.query("rule=='adjacent' and part in ['cal','late']").merge(prev,on=['part','model'],validate='one_to_one')
  z=sim.query("rule=='adjacent'").merge(inject,on=['model','shape','family','amplitude'],validate='one_to_one')
  assert len(df)>=4 and len(z)>=8,(tag,len(df),len(z))
  delta=max(abs(df.confirmation_x-df.confirmation_y).max(),abs(z.exact_x-z.exact_y).max())
  print(tag,len(df),len(z),diff,delta,flush=True)
  assert delta<1e-7
  rows.append([tag,len(g),len(set(g)),len(df),len(z),delta,diff])
 write('audit_baselines',rows,'cohort windows groups background_checks injection_checks maximum_error prefix_error')
 a,j,prior,e,w=build();g=a['grp'][j];f=a['period'][j];ok=a['step'][j]>=51
 c=ok&(f==1);b=ok&(f==2)
 long=table(D,'long_effect').query("rule=='two' and method=='bounded'")
 match=table(D,'match_replay').query("method=='bounded' and quantile==0.99")
 z=long.merge(match,on=['rise_hours','family'],validate='one_to_one')
 assert len(z)==8 and np.allclose(z.plateau_fraction_x,z.plateau_fraction_y)
 v=table(D,'split_effect').query("method=='bounded' and center=='median' and rule=='joint'").iloc[0]
 for key in ['common','single']:
  assert abs(v[key]-long.query("family==@key and rise_hours==72").plateau_fraction.iloc[0])<1e-7
 r=e[j]-np.einsum('ij,ijk->ik',w['bounded'],e[prior]);rows=[]
 for center in ['mean','trim','median']:
  z=np.zeros((len(j),9));z[1:]=abs(section(r,center))
  values={'joint':[],'split':[]}
  for drop in [None]+list(np.unique(g[c])):
   mask=c if drop is None else c&(g!=drop)
   p=z[mask];gs=g[mask];v=np.array([quantile(x,gs,.9) for x in p.T])
   q=v*quantile((p/v).max(1),gs,.99)
   sp=v*quantile((p[:,1:]/v[1:]).max(1),gs,.995);sp[0]=quantile(p[:,0],gs,.995)
   for label,x in [('joint',q),('split',sp)]:
    hit=(z[b]>x).any(-1)
    values[label].append([x[0],np.median(x[1:]),meanby(hit,g[b]).mean()])
  for label,L in values.items():
   arr=np.array(L)
   for k,key in enumerate(['common_cut','median_local_cut','background']):
    rows.append([center,label,key,len(arr)-1,arr[0,k],*np.quantile(arr[1:,k],[0,.5,1])])
 write('audit_calibration',rows,'center rule metric omissions all_groups minimum median maximum')
 print('COMPLETE')
if __name__=='__main__':check()

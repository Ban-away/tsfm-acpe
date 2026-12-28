"""Directional detection conditional on each original background. Temperature perturbations only."""
from fit29 import modes,signature_fit,label
from features29 import *
def quantile(v,g,prob=.99):
 wt=counts(g);order=np.argsort(v)
 return v[order[np.searchsorted(np.cumsum(wt[order]),prob-1e-12)]]
def splitdata():
 w,g,f,t=dataset()
 amp=abs(w[:,-8:,1].mean(1)-w[:,56:64,1].mean(1))
 hist=w[:,:64,1].std(1)
 groups=slices(g,f,t)
 groups.update({'mild':np.flatnonzero((f==2)&(amp<150)),'strong':np.flatnonzero((f==2)&(amp>=150)),
  'lowvar':np.flatnonzero((f==2)&(hist<20)),'highvar':np.flatnonzero((f==2)&(hist>=20))})
 groups['small_grid']=groups['grid'][amp[groups['grid']]<60]
 groups['moving_grid']=groups['grid'][amp[groups['grid']]>=60]
 groups['newsegments']=groups['grid'][~np.isin(g[groups['grid']],g[f==2])]
 groups={k:v for k,v in groups.items() if len(v)}
 Y=block(center(w[:,:,9:10]))[:,:,0]
 return g,f,t,Y,groups,amp,hist
def options(card):
 base=np.load(R/f'base{card}.npz');key=signature_fit(card)
 assert base['sig']==key and base['err']<1e-8 and base['tail']<1e-8
 ref=base['ref'];one=np.ones_like(ref)
 yield 'fixed',ref,one
 yield 'ridge',ref,base['scale']
 for mode in modes:
  z=[np.load(R/f'{mode}{card}_{s}.npz') for s in seeds]
  assert all(q['sig']==key for q in z)
  mu=np.mean([q['mu'].astype(float) for q in z],axis=0)
  scale=np.mean([q['scale'].astype(float) for q in z],axis=0)
  assert (scale>0).all()
  yield mode,mu,scale
  if mode=='query':
   yield 'update_only',mu,one
   yield 'scale_only',ref,scale
   for seed,o in zip(seeds,z):yield 'seed'+str(seed),o['mu'].astype(float),o['scale'].astype(float)
def patterns():
 t=(np.arange(96)+.5)
 for name,u in [('ramp',t/96),('step',np.ones(96)),('delay',np.maximum(t-32,0.)/96),('tenmin',t/600)]:
  yield name,np.array([u[16:32].mean(),u[80:96].mean()])
def rates(e,cut,p,A):
 clean=(abs(e)<=cut).all(1)
 # Closed-form critical amplitudes. Direct simulation is used as the independent check.
 use=p>0
 bound=np.stack([((cut[:,use]-sign*e[:,use])/p[use]).min(1) for sign in (-1,1)],1)
 ok=clean[:,None]&(bound<A)
 actual=np.stack([clean&((sg*e+p*A)>cut).any(1)&((sg*e+p*A)>=-cut).all(1) for sg in (-1,1)],1)
 assert np.array_equal(ok,actual)
 zero=(p*A>cut).any(1)
 return np.column_stack([~clean,ok.mean(1),ok.all(1),ok.any(1),ok,zero])
def fitcut(e,s,g,c,rate=.01):
 pk=(abs(e)/s).max(1);k=quantile(pk[c],g[c],1-rate)
 q=k*s
 # Preserve strict equality at the selected calibration score.
 tie=(abs(e)/s)==k;q[tie]=abs(e[tie])
 return pk,k,q
def matched(e,s,grp,level):
 pk,k,q=fitcut(e,s,grp,np.arange(len(e)),level)
 A=rates(e,q,np.array([.25,88/96]),2.)
 B=A.copy();tie=pk==k;B[tie]=[1,0,0,0,0,0,0]
 a=by(A,grp);b=by(B,grp);lo=a[:,0].mean();hi=b[:,0].mean()
 assert lo<=level+1e-8 and hi>=level-1e-8,(lo,hi)
 v0=(level-lo)/max(1e-15,hi-lo)
 return a*(1-v0)+b*v0
def main():
 lock=guard('score')
 g,f,t,Y,groups,amp,hist=splitdata()
 main={};rows=[];other=[];delta=[];sens=[];budget=[];tests=[];compare=[];small=[]
 table=pd.read_csv(Path('reports/s28_codex/alarms.csv')).query("task=='common'").set_index('method')
 profiles=[]
 for key,i in groups.items():
  n=np.unique(g[i],return_counts=True)[1]
  profiles.append([key,len(i),len(n),min(n),np.median(n),max(n),np.median(amp[i]),np.median(hist[i]),np.median(abs(Y[i,1]))])
 write('cohorts',profiles,'cohort points groups smallest median largest movement history_sd abs_response')
 for card in (0,1):
  base=np.load(R/f'base{card}.npz');assert np.max(abs(Y-base['y']))<1e-8
  path=label(card)
  for method,mu,s in options(card):
   e=Y-mu;c=groups['cal'];pk,k,q=fitcut(e,s,g,c)
   calrate=by(pk[c]>k,g[c]).mean()
   assert calrate<=.0100001
   for shape,p in patterns():
    if shape!='ramp' and method not in ('query','fixed','uniform','ridge','dense','plain'):continue
    for A in ([1.,2.,4.] if shape=='ramp' else [2.]):
     if A!=2 and method not in ('query','fixed','uniform','ridge','dense','plain'):continue
     value=rates(e,q,p,A);full=shape=='ramp' and A==2
     for kg,i in groups.items():
      if not full and kg not in ('late','grid','separate'):continue
      if kg not in ('late','grid','separate','cal') and method not in ('query','fixed','ridge','dense','uniform','plain'):continue
      obs=by(value[i],g[i]);n=len(obs)
      if not full:
       other.append([path,method,kg,shape,A,n,len(i),*obs.mean(0)])
       continue
      mae=by(abs(e[i]),g[i]);z=np.column_stack([mae,obs])
      main[path,method,kg]=z
      rows.append([path,method,kg,len(i),n,k,calrate,*z.mean(0),*ci(obs[:,1]),*ci(obs[:,2]),value[i,0].mean(),value[i,1].mean(),np.median(q[i,0]),np.median(q[i,1]),(obs[:,0]>0).sum()])
      if method=='fixed' and kg=='late':
       ref=table.loc[['commonP','commonNP'][card]]
       assert max(abs(ref.threshold-k),abs(ref.background-obs[:,0].mean()),abs(ref.exact-obs[:,1].mean()))<1e-7
      if kg in ('late','separate') and method in ('query','uniform','fixed','ridge','dense','standalone','plain','instant'):
       for bp in [.01,.03,.05]:
        v=matched(e[i],s[i],g[i],bp)
        budget.append([path,method,kg,bp,n,*v.mean(0)])
   for kg in ('late','grid','separate'):
    i=groups[kg]
    if method not in ('query','fixed','ridge','dense','uniform','plain'):continue
    cuts=np.array([quantile(pk[c[g[c]!=j]],g[c[g[c]!=j]]) for j in np.unique(g[c])])
    aa=by(pk[i,None]>cuts[None],g[i]).mean(0)
    sens.append([path,method,kg,*np.quantile(cuts,[0,.5,1]),*np.quantile(aa,[0,.5,1])])
   if method in ('query','uniform','ridge','dense','fixed'):
    for kg in ('late','separate'):
     i=groups[kg];n=np.unique(g[i],return_counts=True)[1]
     for j in (1,5,20,100):
      a=main[path,method,kg][n>=j]
      if len(a):small.append([path,method,kg,j,len(a),*a.mean(0)[:5]])
  print('processed',path,flush=True)
 for path in ('P','M'):
  for kg in ('late','grid','separate'):
   for name,ctrl in [('query',m) for m in ['uniform','instant','external','dense','plain','standalone','ridge','fixed','update_only','scale_only']]+[('ridge','fixed'),('uniform','fixed'),('dense','fixed')]:
    a=main[path,name,kg];b=main[path,ctrl,kg]
    for j,key in enumerate(('mae32','mae96','background','detection','both')):
     d=a[:,j]-b[:,j];delta.append([path,name,ctrl,kg,key,len(d),sum(d>0),d.mean(),*ci(d)])
 for kg in ('late','grid','separate'):
  for m in ('query','fixed','ridge','dense','uniform'):
   a=main['M',m,kg];b=main['P',m,kg]
   for j,key in enumerate(('mae32','mae96','background','detection','both')):
    d=a[:,j]-b[:,j];compare.append([m,kg,key,len(d),d.mean(),*ci(d)])
 keys='background detection both either minus plus zero_error'
 write('score',rows,'path method cohort points groups multiplier calibration mae32 mae96 '+keys+' hit_lo hit_hi both_lo both_hi pooled_bg pooled_hit q32_median q96_median triggered_groups')
 write('shape',other,'path method cohort shape amp groups points '+keys)
 write('gain',delta,'path method control cohort metric groups positive delta low high')
 write('change',compare,'method cohort metric groups delta low high')
 write('sensitivity',sens,'path method cohort multiplier_min multiplier_med multiplier_max bg_min bg_med bg_max')
 write('budget',budget,'path method cohort rate groups '+keys)
 write('counts',small,'path method cohort minimum groups mae32 mae96 background detection both')
 print('COMPLETE evaluation')
if __name__=='__main__':main()

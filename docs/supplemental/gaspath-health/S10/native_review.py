from fit10 import *
def crit(s,g):
 _,ix,cnt=np.unique(g,return_inverse=True,return_counts=True)
 p=np.argsort(s);w=1/cnt[ix[p]]
 return s[p[np.searchsorted(w.cumsum(),.95*w.sum())]]
def ci(a):
 return np.quantile(np.random.default_rng(42).choice(a,(5000,len(a))).mean(1),[.025,.975])
def review(folder=R,tag=''):
 rows=[];alerts=[];pair=[];stages=[]
 for h in [32,96]:
  ids,ss,seg,(tr,ca,te),Y,P,H=align(h)
  a=np.load(folder/f'continuation{h}.npz')
  assert np.array_equal(a['ss'],ss) and np.array_equal(a['ids'],ids)
  pred={k:a[k] for k in a.files if k not in ('ids','sig','ss')}
  lag=3 if h==32 else 7
  scores={};clean=te.copy()
  t=tb.time.values[ids]
  last=None
  for i in np.flatnonzero(te):
   if last is not None and (t[i]-last)<=np.timedelta64(64+h,'s'):clean[i]=False
   else:last=t[i]
  for name,z in pred.items():
   e=abs(Y-z)
   assert e.shape==Y.shape and np.isfinite(e).all()
   for label,m in [('cal',ca),('late',te),('thinned',clean),('up',te&(tb.step.values[ids]>0)),('down',te&(tb.step.values[ids]<0))]:
    v=meanby(e[m].mean(1),seg[m])
    rows.append([h,name,label,m.sum(),len(v),*v.mean(0)])
    if label=='late':scores[name]=v
   for j,time in enumerate(ss):
    stages.append([h,name,time,*meanby(e[te,j],seg[te]).mean(0)])
   err=Y[:,:,2]-z[:,:,2]
   s0=abs(err).max(1)
   level=crit(s0[ca],seg[ca]);baseline=s0>level
   def alert(t):
    return meanby(t[te].astype(float),seg[te]).mean()
   for scenario in ['delay4','delay8','ramp1','ramp-1']:
    if scenario.startswith('delay'):
     r=int(scenario[5:])
     shift=raw[ids[:,None],256+np.maximum(ss-r,0)[None,:],9]-raw[ids[:,None],256+ss[None,:],9]
    else:shift=np.clip(ss/32,0,1)*int(scenario[4:])
    alarm=abs(err+shift).max(1)>level
    alerts.append([h,name,scenario,level,alert(baseline),alert(alarm),alert(alarm&~baseline),alert(baseline&~alarm),alert(alarm)-alert(baseline)])
  for name in ['phys_uni0','phys_group0','combined_uni0','combined_group0']:
   for other in ['phys','combined','combined_history_0',name.split('_')[0]+'_decay','rand']:
    b=scores[other] if other!='rand' else np.mean([scores[name[:-1]+str(rd)] for rd in [1,2,3]],0)
    for i,field in enumerate(['speed','pressure','temp','trim']):
     d=(scores[name]-b)[:,i]
     pair.append([h,name,other,field,len(d),d.mean(),*ci(d),sum(d<0),-100*d.mean()/b[:,i].mean()])
  for k in ['phys','phys_decay','phys_uni0','phys_group0','combined','combined_decay','combined_uni0','combined_group0','combined_history_0']:
   print(h,k,scores[k].mean(0).round(5))
 for name,allrows,head in [('scores',rows,'seconds method period events runs speed pressure temp trim'),('pairs',pair,'seconds method other field runs diff lo hi wins improvement'),('stress',alerts,'seconds method scenario threshold bg disturbed added removed net'),('stages',stages,'seconds method at speed pressure temp trim')]:
  pd.DataFrame(allrows,columns=head.split()).to_csv(D/(tag+name+'.csv'),index=False,float_format='%.9f')
if __name__=='__main__':review(tag='native_')

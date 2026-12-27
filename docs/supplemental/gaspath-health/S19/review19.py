from fit19 import *
def pair(x):
 rng=np.random.default_rng(11639)
 return [len(x),int(sum(x<0)),np.mean(x),*np.quantile(rng.choice(x,(5000,len(x))).mean(1),[.025,.975])]
def confirm(x):
 u=np.lib.stride_tricks.sliding_window_view(x,3,axis=-1)
 return np.maximum(u.min(-1),0)-np.maximum(-u.max(-1),0)
def report():
 lock=guard('review')
 rows=[];sub=[];mon=[];diff=[]
 for H in [96,32]:
  v,a,i,t,scale,y=data(H);g=a[i,1];tr,cal,test=[a[i,2]==k for k in range(3)]
  preds=dict(np.load(R/f'pred{H}.npz'))
  if H==96:preds.update(dict(np.load(R/'morepred96.npz')))
  errors={name:abs(z-y) for name,z in preds.items()}
  for prefix,kind in [('', 'sync'),('','stage')]+([('long_','sync'),('long_','memory')] if H==96 else []):
   errors[prefix+'random_'+kind]=np.mean([errors[prefix+'r'+str(k)+'_'+kind] for k in range(1,4)],0)
  pairs=[('pre_stage',x) for x in ['pre_sync','pre_wrong','pre_reverse','pre_fixed','random_stage','base','lowpass','lag','raw']]+[('pre_sync','random_sync')]
  if H==96:
   pairs+=[('long_pre_memory',x) for x in ['long_pre_sync','long_pre_stage','long_pre_slow','long_random_memory','lowpass','memory_read','long_read','pre_sync']]
   pairs+=[('long_pre_sync','pre_sync'),('long_pre_stage','pre_stage'),('long_read','lowpass'),('long_pre_sync','long_random_sync')]
  for desc,b in [('all',test),('up',test&(a[i,3]>0)),('down',test&(a[i,3]<0)),('unseenS3',test&(a[i,5]==0)),('early',test&(t<=32)),('later',test&(t>=48))]:
   if not b.any():continue
   byseg={name:group(z[b],g[b]) for name,z in errors.items()}
   for k,r in byseg.items():sub.append([H,desc,k,b.sum(),len(r),r.mean()])
   for m,n in pairs:
    x=byseg[m];ref=byseg[n]
    rows.append([H,desc,m,n,x.mean(),ref.mean(),100*(x.mean()/ref.mean()-1),*pair(x-ref)])
  if H!=96:continue
  C=a[:,2]==1;T=a[:,2]==2;G=a[T,1]
  ref=None;cache={}
  for k in ['pre_sync']+[name for name in preds if name!='pre_sync']:
   r=(y-preds[k]).reshape(len(a),-1)
   phase=t.reshape(len(a),-1)
   score=abs(confirm(r)).max(1)
   cut=np.quantile(score[C],.95,method='higher')
   if ref is None:ref=cut
   for mode,h in [('own',cut),('fixed',ref)]:
    quiet=score[T]<=h;bg=group(1-quiet,G)
    for shape,profile in [('step',np.ones_like(phase)),('linear',(phase-1)/96)]:
     for amp in [1,2,4]:
      success=[]
      for sign in [-1,1]:
       z=confirm(r[T]+amp*sign*profile[T]);hit=abs(z)>h
       correct=hit.any(1)&(sign*z[np.arange(len(z)),hit.argmax(1)]>h)&quiet
       success.append(group(correct,G))
      rate=np.mean(success,0);key=(mode,shape,amp)
      if k=='pre_sync':cache[key]=rate
      mon.append([k,mode,shape,amp,h,(score[C]>h).mean(),sum(~quiet),bg.mean(),rate.mean()])
      diff.append([k,mode,shape,amp,*pair(rate-cache[key])])
 write('paired_error',rows,'window subset model reference mae ref_mae percent segments lower_mae delta low high')
 write('subgroup',sub,'window subset model points segments mae')
 write('response',mon,'model threshold path amplitude halfwidth calibration background_count background_rate success')
 write('response_diff',diff,'model threshold path amplitude segments fewer_success delta low high')
 print('COMPLETE')
if __name__=='__main__':report()

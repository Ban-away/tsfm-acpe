from profile17 import windows
from step17 import *
def run():
 lock=guard('audit')
 js,ext,vp=windows()
 early=I[te&(age>=301)&(age<minimum)&np.isin(s,gs)]
 assert not np.intersect1d(js,jt).size and not np.intersect1d(early,jt).size
 parts={'long':jt,'early':early,'short':js}
 assert np.array_equal(np.sort(np.concatenate(list(parts.values()))),I[te&(age>=301)])
 # Evaluate the arithmetic and median targets consistently across methods.
 ref=hourly('none')
 diff=ref-np.roll(ref,288,0)
 z,floor=gradient();slow=calibration(z,.0025,.75)
 rows=[];scores=[];branches=[];pairs=[];errs={}
 with np.load(R/'profile_transitionfine.npz') as file:
  b=np.zeros((n,2,8));b[file['idx']]=file['base']
  fp=calibration(b[:,0]/np.sqrt(b[:,1]+np.median(b[jc,1],0)),.0025,.75)
 for part,j in parts.items():
  if part=='long':
   loc=slow[2][j]
  else:
   v=calculate(ref[j[:,None,None]+np.arange(-2,1)[:,None]-np.arange(24,-1,-1)*12])
   loc=(flags(v[...,0,:]/np.hypot(v[...,1,:],floor),slow)!=0).any((1,2))
  for mode in ['original','readout','mean','robust']:
   d=change('pre',mode);mu,w,ca=criterion(d)
   cm=ca[j];fast=fp[2][j];bg=loc|cm|fast
   span=np.ptp(x[q[j[:,None]-np.arange(289)],1],axis=1)
   scores.append([mode,part,len(set(s[j])),len(j)/12,cm.mean(),loc.mean(),fast.mean(),bg.mean(),events(j[bg]),len(set(s[j[bg]])),(span>=100).mean(),np.median(span),np.median(abs(component(d[j]))),np.quantile(abs(component(d[j])),.95)])
  for label,cond in [('quiet',span<100),('vary',span>=100)]:
   if not cond.any():continue
   k=j[cond]
   branches.append([part,label,len(k)/12,len(set(s[k])),cm[cond].mean(),loc[cond].mean(),fast[cond].mean(),bg[cond].mean()])
 for k in ['pre','shortOnly','raw','rand1','rand2','rand3']:
  for mode in ['readout','mean','robust']:
   d=change(k,mode)
   pred=(diff-d).mean(1)
   assert abs((diff-d)-pred[:,None]).max()<1.e-6
   for typ,obs in [('mean',diff.mean(1)),('median',np.median(diff,1))]:
    for label,j in parts.items():
     a=abs(obs[j]-pred[j]);rr=by(a,s[j]);errs[k,mode,typ,label]=rr
     rows.append([k,mode,typ,label,rr.mean(),a.mean(),np.quantile(a,.95)])
 for typ in ['mean','median']:
  for part in parts:
   for k,mode in [('pre','mean'),('pre','readout')]+[(a,'robust') for a in ['shortOnly','raw','rand1','rand2','rand3']]:
    d=errs['pre','robust',typ,part]-errs[k,mode,typ,part]
    pairs.append([typ,part,k,mode,d.mean(),*ci(d),sum(d<0),sum(d>0)])
 save('segments',scores,'mode part runs hours common slow fast total events alerted_runs varying_fraction median_power_span median_abs_deviation p95_abs_deviation')
 save('segment_load',branches,'part load hours runs common slow fast total')
 save('targets',rows,'model mode target part run_mae point_mae p95')
 save('target_pairs',pairs,'target part model mode diff lo hi wins losses')
 print('COMPLETE')
if __name__=='__main__':run()

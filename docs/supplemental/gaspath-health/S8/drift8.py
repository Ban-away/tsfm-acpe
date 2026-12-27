"""Evaluate finite-window accumulation on unchanged streams. No threshold fitting."""
from replay8 import *
rows=[]
for k in ['multiscale','ridge','raw','pre_shared','pre_branch','rand_branch']:
 pred=loadpred(k)
 yhat=sums(pred)
 for phase,m in [('cal',cal),('late',te)]:
  for w in (1,6,36,144,288):
   i=I[m&(age>=w)]
   true=T[i]-T[i-w];model=yhat[i]-yhat[i-w];err=true-model
   assert np.all(s[i]==s[i-w]) and np.all(tm[i]-tm[i-w]==5*w)
   for label,t in [('common',slice(0,1)),('local',slice(1,9))]:
    def ab(v):return by(abs(v[:,t]).mean(1),s[i]).mean()
    z=err[:,t]
    rows.append([k,phase,5*w,label,len(i),len(np.unique(s[i])),ab(true),ab(model),ab(err),np.median(abs(z)),np.quantile(abs(z),.95),np.median(np.median(abs(z-np.median(z,0)),0))*1.4826])
p=pd.DataFrame(rows,columns='model period minutes type points runs observed_mae predicted_abs residual_mae median_abs q95_abs robust_scale'.split())
p.to_csv(D/'drift.csv',index=False,float_format='%.8f')
for label in ['local','common']:
 print(label,p[(p.period=='late')&(p.type==label)].pivot(index='model',columns='minutes',values='residual_mae').round(4))

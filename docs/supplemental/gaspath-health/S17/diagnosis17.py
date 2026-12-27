from fine17 import windows
from base17 import *
def average(z):
 a=np.zeros_like(z);a[11:]=smooth(z);return a
def run():
 lock=guard('diagnosis')
 js,_,vp=windows();j0=I[te&(age>=301)]
 parts={'long':jt,'early':I[te&(age>=301)&(age<minimum)&np.isin(s,gs)],'short':js}
 z=change('pre','robust')
 mu,w,alarm=criterion(z)
 temperature=hourly('none')
 raw=temperature-np.roll(temperature,288,0)
 u=average(np.column_stack([x[q,1:],y[q,1:3],aux[q,3]]))
 du=u-np.roll(u,288,0)
 rows=[];test=[]
 for part,j in parts.items():
  for label,mask in [('confirmed',alarm[j]),('others',~alarm[j])]:
   m=j[mask];d=raw[m];offset=component(d)[:,0];error=component(z[m])[:,0]
   pred=offset-error
   dd=np.abs(du[m]);ref=m-288
   src=temperature[m]-temperature[ref]
   assert np.allclose(src,d)
   rows.append([part,label,len(m),len(set(s[m])),np.median(abs(offset)),np.median(abs(pred)),np.median(abs(error)),(offset>0).mean(),((d>0).all(1)|(d<0).all(1)).mean(),np.median(np.ptp(d,axis=1)),*np.median(dd,0),np.median(np.abs(u[ref,5])),np.median(np.abs(u[m,5])),np.mean((du[m,3]*offset)>0),np.mean((du[m,4]*offset)>0)])
  for name,k in [('lag24',288),('lag12',144),('lag6',72)]:
   b=average(model('pre','robust'));v=b-np.roll(b,k,0)
   cp=criterion(v)
   m=j[alarm[j]]
   test.append([part,name,len(m),np.median(np.abs(component(v[m]))),cp[2][m].mean(),cp[2][j[~alarm[j]]].mean()])
 save('response_check',rows,'part status points runs median_abs_change median_abs_prediction median_abs_residual positive_ratio all_eight_agree median_range power temp proxy speed pressure inlet_gap_change inlet_gap_ref inlet_gap_now speed_same_sign pressure_same_sign')
 save('lag_check',test,'part lag flagged_by24 median_abs_residual confirmed_fraction confirmed_among_rest')
 print('COMPLETE')
if __name__=='__main__':run()

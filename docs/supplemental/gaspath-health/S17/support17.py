from diagnosis17 import average
from fine17 import windows
from base17 import *
def run():
 lock=guard('corroborate')
 js,_,vp=windows()
 parts={'long':jt,'early':I[te&(age>=301)&(age<minimum)&np.isin(s,gs)],'short':js}
 z=change('pre','robust')
 mu,w,alarm=criterion(z)
 pred=np.mean([np.load(R/f'pre_{sd}_robust.npz')['pred'].astype(float) for sd in (42,123,789)],0)
 a=y[q,1:3].copy();a[ev]-=pred[:,1:3]
 b=average(a);d=b-np.roll(b,288,0)
 # Use joint maximum for corroboration only. No effect on announced alarm.
 med=np.median(d[jc],0);scale=1.4826*np.median(np.abs(d[jc]-med),0)
 strength=abs(triple((d-med)/scale))
 rows=[];st=[]
 for level in [.95,.99,.995]:
  cut=np.quantile(strength[jc].max(1),level)
  confirm=strength>cut
  for part,j in parts.items():
   for name,k in [('confirmed',j[alarm[j]]),('others',j[~alarm[j]])]:
    m=confirm[k]
    rows.append([level,part,name,len(k),*np.median(abs(d[k]-med),0),*m.mean(0),m.all(1).mean(),m.any(1).mean()])
  for amp in [2,4]:
   rise=inject('new',24);v=(rise[:,-1]-rise[:,0])[None,:,None]*np.array([1,-1])*amp
   hit=(((component(z[ix])+v-mu)*np.array([1,-1]))>w).all(1)&~alarm[ids,None]
   st.append([level,amp,rate(hit),rate(hit&confirm[ids].any(1)[:,None]),rate(hit&confirm[ids].all(1)[:,None])])
 save('mechanical',rows,'quantile part group points speed_abs pressure_abs speed_confirm pressure_confirm both either')
 save('mechanical_gate',st,'quantile amplitude common_only require_either require_both')
 print('COMPLETE')
if __name__=='__main__':run()

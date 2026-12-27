from base18 import *
import json
def run():
 lock=guard('audit')
 a=Path(os.environ['A']);fields=json.loads((a/'fields.json').read_text())
 dat=np.memmap(a/'minute.dat',dtype='<f8',mode='r').reshape(-1,len(fields))
 idx=np.argsort(dat[:,0])
 def read(k):return dat[idx,fields.index(k)]
 vals=np.stack([read(f'P{k}_mean') for k in (220,221,222,223,224,227,228,229)],1)
 assert np.allclose(vals[q],y[q,:1]+y[q,3:])
 assert np.allclose(read('P487_mean')[q],aux[q,1]) and np.allclose(read('P86_mean')[q],aux[q,0])
 assert np.allclose(read('P60_mean')[q]*1000,y[q,2]) and np.allclose(read('P262_mean')[q],y[q,1])
 masks=pd.read_pickle('runs/sec_v4/minmask.pkl')
 assert np.array_equal(read('time').astype('int64'),(masks.index-pd.Timedelta(hours=8)).asi8//10**9)
 count=np.stack([read(f'P{k}_count') for k in [155,60,262,279]],1)
 gap=abs(read('P279_mean')-vals.mean(1))
 z=component(change('pre','robust'))[:,0];original=calibration(z[:,None],.005,1.5)[2]
 early=parts['early'];short=parts['short']
 samples={'focus':early[original[early]&(abs(z[early])>10)],'early_alert':early[original[early]],'short_alert':short[original[short]],'long_alert':jt[original[jt]]}
 rows=[];quality=[];trace=[]
 u,y0=shared();p=estimates('pre')
 for key,j in samples.items():
  m=j-288;delta=u[j]-u[m];d=y0[j]-y0[m];pred=p[j]-p[m]
  mm=np.unique((q[np.r_[m,j],None]+np.arange(-55,1)).ravel())
  assert masks.usable.values[mm].all() and (s[j-299]==s[j]).all()
  assert np.isfinite(vals[mm]).all() and np.isfinite(aux[mm,:2]).all()
  assert np.max(gap[mm])<=1 and np.min(count[mm])>=1000 and not np.ptp(count[mm],axis=1).any()
  quality.append([key,len(j),len(set(s[j])),len(mm),np.median(gap[mm]),np.max(gap[mm]),np.max(aux[mm,3]),np.mean((abs(x[mm,0]-x[mm,1])>100)),np.mean(np.ptp(vals[mm],axis=1)>50),np.sum(np.diff(tm[j])>5)+1])
  rows.append([key,len(j),*np.median(delta,0),np.median(component(d)),np.median(pred[:,0]),np.median(z[j]),np.mean((d>0).all(1)|(d<0).all(1)),np.mean((d<0).all(1)),np.mean(abs(delta[:,7])<1),np.mean((delta[:,3]<0)&(delta[:,4]<0)&(delta[:,5]>0))])
  if key=='focus':
   for cut in [0,6,12,18,24]:
    t=j-288+12*cut
    trace.append([cut,len(j),*np.median(u[t]-u[m],0),np.median(component(y0[t]-y0[m]))])
 support=[]
 for name,m in [('fit',fit),('cal',cal),('late',te)]:
  j=I[m&(age>=299)&~np.isin(s,s[samples['focus']])]
  v=u[j]-u[j-288];temp=component(y0[j]-y0[j-288])[:,0]
  match=(abs(v[:,0])<=50)&(abs(v[:,1])<=1)&(abs(v[:,2])<=.5)&(abs(v[:,7])<=10)
  mech=(v[:,3]<-40)&(v[:,4]<-15);vane=v[:,5]>.5
  for label,t in [('matched',match),('mech',match&mech),('vane',match&vane),('both',match&mech&vane)]:
   support.append([name,label,t.sum(),len(set(s[j[t]])),np.sum(t&(temp< -10)),len(set(s[j[t&(temp< -10)]])),np.sum(t&(temp< -15))])
 save('quality',quality,'group points runs distinct_minutes mean_gap_median mean_gap_max inlet_gap_max tracking_gt100 spread_gt50 sequences')
 save('diagnosis',rows,'group points power inlet proxy speed pressure vane fuel command temp_common pred_common residual all_same all_down command_fixed mech_down_vane_up')
 save('progression',trace,'relative_hours points power inlet proxy speed pressure vane fuel command temp_common')
 save('support',support,'period group points runs drop10 drop10_runs drop15')
 print('COMPLETE')
if __name__=='__main__':run()

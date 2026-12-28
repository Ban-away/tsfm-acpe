"""Re-estimate relative timings using independent implementations and signed subgroups."""
from pathlib import Path
import pandas as pd,numpy as np,fcntl
from data23 import arrays,select
D=Path('reports/s25_codex'); R=Path('runs/s25_codex')
def write(name,rows,keys):
 df=pd.DataFrame(rows,columns=keys.split())
 assert df.notna().all().all() and np.isfinite(df.select_dtypes('number')).all().all(),name
 df.to_csv(D/(name+'.csv'),index=False,float_format='%.8f')
def by(x,g,op=np.mean):
 return np.stack([op(x[g==v],axis=0) for v in np.unique(g)])
def interval(x):
 rng=np.random.default_rng(202625);j=rng.integers(len(x),size=(5000,len(x)))
 return np.quantile(np.median(x[j],axis=1),[.025,.975])
def data():
 a=arrays();ix=select(a,96)
 assert (np.diff(a['t'][ix])>=160).all()
 w=a['w'][ix];g=a['g'][ix];f=a['f'][ix]
 assert np.all(np.isfinite(w))
 assert np.allclose(w[:,:,9],w[:,:,-8:].mean(2))
 z=np.load('runs/s24_codex/main96.npz')
 assert np.array_equal(g,z['g']) and np.array_equal(f,z['f']) and np.array_equal(w[:,:,1],z['p'])
 rpm=w[:,:,4];corr=rpm/np.sqrt((w[:,:,6]+273.15)/288.15)
 x=np.stack([w[:,:,1],rpm,corr,w[:,:,5]*1000,w[:,:,9],w[:,:,8],w[:,:,2],w[:,:,3],w[:,:,6]],2)
 return x,w,g,f
def calc():
 lock=open(R/'timing.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 x,w,g,f=data()
 delta=x[:,-8:].mean(1)-x[:,56:64].mean(1)
 dp=delta[:,0];post=f==2;hit=abs(dp)>=60;main=post&hit
 prior=np.ptp(w[:,:64,0],1)>1
 groups=[('main',main),('up',main&(dp>0)),('down',main&(dp<0)),('smaller',main&(abs(dp)<150)),('larger',main&(abs(dp)>=150)),('prior',main&prior),('quiet',main&~prior),('fit',(f==0)&hit),('cal',(f==1)&hit),('command_all',post)]
 rows=[];resp=[];raw=[];summary=[];drop=[];relative=[];pair={}
 for tag,b in groups:
  direction=np.sign(dp[b]) if tag!='command_all' else np.sign(w[b,67,0]-w[b,63,0])
  q=g[b];v=delta[b];origin=x[b,56:64].mean(1)
  for j,key in enumerate(['power','gasrpm','corrected','pressure_kpa','temperature','powerrpm','supply','vane','inlet']):
   r=v[:,j]
   resp.append([tag,key,len(r),len(set(q)),np.mean(direction*r>0),by((direction*r>0)*1.,q).mean(),by(abs(r),q).mean(),np.median(abs(r)),np.quantile(abs(r),.95)])
   if j in (0,1,2,5):relative.append([tag,key,len(r),np.median(abs(r/origin[:,j]))*100])
  for j,key in [(2,'corrected'),(3,'pressure_kpa'),(4,'temperature')]:
   diff=(x[b,-8:,j].mean(1)-x[b,-24:-16,j].mean(1))*direction
   summary.append([tag,key,len(diff),np.median(diff),np.median(abs(diff)),np.mean(diff>0),np.median(abs(diff)/np.maximum(abs(v[:,j]),1.e-6))])
  tests=[('standard',8,96,3,.50,2,0),('events',8,96,3,.50,2,0)]
  if tag=='main':
   tests+=[('early',8,96,3,.25,2,0),('late',8,96,3,.75,2,0),('one',8,96,1,.50,2,0),('five',8,96,5,.50,2,0),('edges4',4,96,3,.50,2,0),('edges16',16,96,3,.50,2,0),('stop64',8,64,3,.50,2,0),('stop32',8,32,3,.50,2,0),('raw',8,96,3,.5,1,0),('pressure',8,96,3,.5,3,0),('unscaled',8,96,3,.5,2,0)]
   tests+=[('exclude'+str(i),8,96,3,.5,2,i) for i in range(1,9)]
  for label,edges,h,k,level,up,omit in tests:
   a=x[b].copy()
   if omit:a[:,:,4]=np.delete(w[b,:,-8:],omit-1,axis=2).mean(2)
   u=a[:,64:64+h]-a[:,64-edges:64].mean(1,keepdims=True)
   mult=direction if tag=='command_all' or label=='unscaled' else direction*200/abs(dp[b])
   u=u[:,:,[up,4]]*mult[:,None,None]
   if label!='events':u=by(u,q,np.median)
   end=u[:,-edges:].mean(1)
   ok=np.lib.stride_tricks.sliding_window_view(u>=level*end[:,None],k,axis=1).all(-1)
   valid=(end>0).all(1)&ok.any(1).all(1)
   lag=ok[valid].argmax(1);d=lag[:,1]-lag[:,0]
   if not len(d):continue
   if label=='events':
    raw.append([tag,len(u),len(d),len(set(q[valid])),(d>0).sum(),*np.quantile(d,[.1,.25,.5,.75,.9]),np.median(by(d,q[valid],np.median))])
    continue
   rows.append([tag,label,len(q),len(u),len(d),int((d>0).sum()),*np.median(lag,0),np.median(d),*interval(d),*np.quantile(d,[.25,.75])])
   if label=='standard' and tag in ['up','down','quiet','prior','smaller','larger']:pair[tag]=dict(zip(np.unique(q)[valid],d))
   if tag=='main' and label=='standard':
    assert len(d)==32 and sum(d>0)==31 and np.median(d)==9 and b.sum()==182
    for i in range(len(d)):drop.append(np.median(np.delete(d,i)))
 print('leave-one segment out',min(drop),max(drop))
 write('relative',relative,'subset variable events median_relative_percent')
 paired=[]
 for p,r in [('down','up'),('quiet','prior'),('smaller','larger')]:
  u,v=pair[p],pair[r];diff=np.array([u[k]-v[k] for k in sorted(u.keys()&v.keys())])
  paired.append([p,r,len(diff),sum(diff>0),sum(diff==0),np.median(diff),*interval(diff)])
 write('contrasts',paired,'first second paired_groups positive tied median low high')
 write('lag',rows,'subset test events segments eligible later shaft_or_pressure exhaust paired low high q25 q75')
 write('event_lag',raw,'subset events eligible groups later p10 q25 median q75 p90 median_of_group_medians')
 write('responses',resp,'subset variable events groups event_agree segment_agree segment_abs median_abs p95_abs')
 write('tail',summary,'subset variable events signed_median absolute_median still_moving median_abs_share')
 print('complete')
if __name__=='__main__':calc()

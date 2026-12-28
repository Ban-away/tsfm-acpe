"""Paired reference 320 seconds earlier. Non-overlap and continuous history required."""
from score29 import *
from data23 import full,period
def feature(a,b):
 def z(w):
  x=w[:,:,1].reshape(len(w),10,16).mean(2)
  env=w[:,56:64,6:8].mean(1)
  return np.column_stack([x/(100*np.sqrt(10)),env/np.array([2.,.5])])
 x=z(b)-z(a)
 delta=b[:,-16:,9].mean(1)-a[:,-16:,9].mean(1)
 change=b[:,-16:,9].mean(1)-b[:,56:64,9].mean(1)
 return np.column_stack([x,delta,change])
def pairs(export=False):
 m=pd.read_pickle('runs/sec_v4/minmask.pkl')
 tm=m.index.to_numpy(dtype='datetime64[m]').astype(int)
 val=m.usable.to_numpy();r=m.segment.to_numpy()
 rows=[];items=[];total=0
 for path in sorted(Path('runs/s23_codex/monthly').glob('??????.npy')):
  x=np.load(path,mmap_mode='r')
  start=np.arange(((int(x[0,0])+1799)//1800)*1800,int(x[-1,0])+1,1800)
  t=x[:,0].astype(int)
  ids=np.searchsorted(t,start)
  assert (np.diff(t)>0).all()
  for lo in range(0,len(ids),320):
   k=ids[lo:lo+320];beg=start[lo:lo+320]
   b=x[(k[:,None]+np.arange(-320,160)).clip(0,len(t)-1)]
   complete=(b[:,:,0]==beg[:,None]+np.arange(-320,160)).all(1)
   valid=np.isfinite(b).all((1,2))&(b[:,:,2]>=1200).all(1)&(b[:,:,5]>=10000).all(1)&(b[:,:,10]>=7000).all(1)
   ix=np.searchsorted(tm,b[:,:,0]//60);assert (tm[ix]==b[:,:,0]//60).all()
   ok=complete&valid&val[ix].all(1)&(r[ix]==r[ix[:,:1]]).all(1)
   total+=ok.sum()
   if ok.any():items.append((beg[ok],r[ix[ok,0]],feature(full(b[ok,:160]),full(b[ok,-160:]))))
 t,g,h=[np.concatenate(z) for z in zip(*items)]
 assert (np.diff(t)>=1800).all() and len(t)==total
 f=period(t+64);u,j,inverse=np.unique(g,return_index=True,return_inverse=True)
 keep=f==f[j][inverse]
 _,gg,ff,_=load()
 assert not np.isin(g[keep&(f==2)],gg[ff<2]).any()
 assert not np.isin(g[keep&(f<2)],gg[ff==2]).any()
 assert len(np.unique(g[keep]))==sum(len(np.unique(g[keep&(f==l)])) for l in range(3))
 z=np.load(R/'grid.npz')
 idx=np.searchsorted(z['t'],t[f==2]+64)
 assert (z['t'][idx]==t[f==2]+64).all() and (z['g'][idx]==g[f==2]).all()
 sup=(np.linalg.norm(h[:,:12],axis=1)<=1)&keep
 for code,name in enumerate(('fit','cal','late')):
  mask=f==code;use=mask&sup
  rows.append([name,sum(mask),sum(mask&~keep),len(set(g[mask&keep])),sum(use),len(set(g[use])),by(sup[mask&keep],g[mask&keep]).mean()])
 write('support',rows,'cohort continuous overlap_dropped groups supported supported_groups balanced_fraction')
 if export:atomic(R/'pair_index.npz',t=t[sup],g=g[sup],f=f[sup],h=h[sup])
 return h[sup],g[sup],f[sup]
def event_data():
 from stress29 import event
 v,off=event()
 assert off[0]==-160 and off[-1]==160
 a,b=v[:1],v[-1:]
 h=feature(a,b)
 d=b[:,-16:].mean(1)-a[:,-16:].mean(1)
 probes=d[0,-8:]
 assert np.allclose(probes.mean(),d[0,9])
 extra=[d[0,1],d[0,4],d[0,5]*1000,d[0,6],d[0,7],probes.min(),probes.max(),sum(probes<0)]
 return h,extra
def main():
 lock=guard('anchor')
 h,g,f=pairs(export=True);ev,extra=event_data()
 tr=f==0;c=f==1;i=f==2
 x=h[:,:12];wt=counts(g[tr]);sd=np.sqrt(wt@(x[tr]**2)).clip(1.e-6);v=x/sd
 m=v[tr].T*wt;b=np.linalg.solve(m@v[tr]+.01*np.eye(12),m@h[tr,12])/sd
 rows=[];case=[]
 def u(h):
  return {'level':h[:,12],'adjust':h[:,12]-h[:,:12]@b,'increment':h[:,13]}
 for key,e in u(h).items():
  q=quantile(abs(e[c]),g[c])
  original=abs(e[i])>q;rp=by(original,g[i]);calrate=by(abs(e[c])>q,g[c]).mean()
  assert calrate<=.01000001
  val=u(ev)[key][0]
  case.append([key,np.linalg.norm(ev[0,:12]),*extra,ev[0,12],val,q,abs(val)>q])
  for A in [2.,4.]:
   y=[]
   for sign in (-1,1):
    a=h.copy();a[:,12]+=sign*A
    v=u(a)[key]
    assert np.allclose(v-e,sign*A*(key!='increment'))
    y.append((sign*v[i]>q)&~original)
    a[:,12]-=sign*A
    assert np.allclose(u(a)[key],e)
   ok=np.column_stack(y);j=by(ok.all(1),g[i])
   rows.append([key,A,i.sum(),len(set(g[i])),q,calrate,rp.mean(),original.mean(),by(ok,g[i]).mean(),j.mean(),*ci(j),by(abs(e[i]),g[i]).mean()])
 write('anchor',rows,'method amp points groups threshold calibration background pooled_bg detection both low high mae')
 write('anchor_event',case,'method distance delta_power delta_rpm delta_press delta_inlet delta_proxy lowest_drop highest_drop negatives delta_temp residual cut alarm')
 print('COMPLETE anchor')
if __name__=='__main__':main()

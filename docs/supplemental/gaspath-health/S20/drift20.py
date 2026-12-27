from rank20 import *
def main():
 lock=guard('drift')
 a,h,T=load();j,r,d=get();m=a[j,3]==2
 js=j[m];g=a[js,0];H=np.unique(a[:,0],return_index=True)[1]
 ix=H[np.argsort(a[H,1])];assert (np.diff(a[ix,1])>0).all()
 seq=np.searchsorted(a[ix,1],a[:,1]);assert np.array_equal(a[ix[seq],0],a[:,0])
 y=np.c_[T.mean(1),loc(T)];cols=np.arange(9)[None,:,None]
 rows=[];dist=[];sus=[]
 for k,z in dict(np.load(R/'selected.npz')).items():
  zz=z[m];v=y[zz,cols];v0=np.median(v,2)
  # For each target separately the selected references are invariant to a target-only shift.
  # A common offset does not affect the mean channel's ranking either.
  delta=seq[js,None,None]-seq[zz]
  assert delta.min()>0
  for cap in [0,1,3,5,10,20,'late']:
   mask=(a[zz,3]==2) if cap=='late' else delta<=cap
   for amp in [4,8]:
    rates=[]
    for sign in [-1,1]:
     rates.append(1-(np.median(v+sign*amp*mask,2)-v0)/(sign*amp))
    rates=np.array(rates)
    assert rates.min()>-1e-8 and rates.max()<1+1e-8
    for branch,sl in [('common',slice(0,1)),('local',slice(1,None))]:
     z0=rates[:,:,sl];u=by(z0.mean((0,2)),g)
     rows.append([k,branch,cap,amp,len(u),u.mean(),by((z0<.01).mean((0,2)),g).mean(),by((z0>.99).mean((0,2)),g).mean()])
  for branch,sl in [('common',slice(0,1)),('local',slice(1,None))]:
   lag=np.median((a[js,None,None,4]-a[zz[:,sl],4])/1440,axis=(1,2))
   err=abs(y[js,sl]-v0[:,sl]).mean(1)
   for low,high in [(0,7),(7,30),(30,90),(90,365),(365,5000)]:
    sel=(lag>=low)&(lag<high)
    if sel.any():dist.append([k,branch,low,high,sel.sum(),len(set(g[sel])),by(err[sel],g[sel]).mean()])
 write('retention',rows,'model metric prior_segments amplitude segments retained absorbed intact')
 write('age',dist,'model metric min_days max_days windows segments segment_mae')
 print('COMPLETE')
if __name__=='__main__':main()

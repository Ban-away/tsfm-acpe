from base18 import *
def run():
 lock=guard('timing')
 with np.load(R/'focused_seconds.npz') as data:v=data['v'];cols=data['cols'].tolist()
 assert v.shape==(1200,len(cols)) and np.isfinite(v).all()
 pv=v[:,0];assert np.ptp(pv[300:900])==0
 ix=np.flatnonzero(np.diff(pv)!=0)+1
 save('setpoint',[[len(v),len(ix),ix[-1]-600,pv[-1]-pv[0],np.ptp(pv[300:900]),np.ptp(v[300:900,1])]],'seconds transitions last_relative_s total_change command_range10 power_range10')
 rows=[];lag=[];checks=[]
 for l,r in [(360,480),(390,510),(420,540),(480,570)]:
  a=v[l:r];b=v[1200-r:1200-l]
  pre=np.median(a,0);d=np.median(b,0)-pre
  noise=1.4826*np.maximum(np.median(abs(a-pre),0),np.median(abs(b-pre-d),0))
  rows.append([l-600,r-600,*d[:12],np.all(d[12:]<0)])
  for h in [3,5,10]:
   z=np.lib.stride_tricks.sliding_window_view(v,h,axis=0).mean(-1)
   reach={}
   for k in [262,60,86,487,279,*cols[12:]]:
    c=cols.index(k);hit=np.sign(d[c])*(z[:,c]-pre[c])>=abs(d[c])*.5
    k0=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(hit,10).all(1))+h-1
    k0=k0[(k0>=540)&(k0<720)]
    assert len(k0),(l,h,k)
    reach[k]=int(k0[0]-600)
    checks.append([l-600,h,k,d[c],noise[c],int(abs(d[c])>3*noise[c]),reach[k]])
   lag.append([l-600,h,reach[279],*[reach[279]-reach[k] for k in (262,60,86,487)],np.min([reach[k] for k in cols[12:]]),np.max([reach[k] for k in cols[12:]])])
 save('plateau',rows,'start stop command power inlet1 inlet2 proxy speed pressure_mpa supply vane valve output_speed temp all_down')
 save('crossings',checks,'start smooth_seconds channel change plateau_noise over_three t50')
 save('lag',lag,'start smooth_seconds temp_t50 temp_minus_speed temp_minus_pressure temp_minus_supply temp_minus_vane earliest_probe latest_probe')
 print('COMPLETE')
if __name__=='__main__':run()

"""Audit cross-table units and selected signal equivalence at matched timestamps."""
from timing25 import *
import json
def audit():
 lock=open(R/'point.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 from measure25 import fields
 v=np.load(R/'minute.npy',mmap_mode='r')
 m=pd.read_pickle('runs/sec_v4/minmask.pkl')
 assert np.array_equal(v[:,0],m.index.to_numpy(dtype='datetime64[s]').astype(int))
 base=Path('runs/minute_v1');key=json.load(open(base/'fields.json'))
 a=np.memmap(base/'minute.dat',dtype='<f8',mode='r').reshape(len(m),len(key))
 ix=np.argsort(a[:,0]);assert np.array_equal(a[ix,0]+28800,v[:,0])
 def col(k):return a[ix,key.index('P%d_mean'%k)]
 check=[]
 for k in [60,155,262,263,270,279,487]:
  u=v[:,fields.index('P'+str(k))+1];z=col(k)
  assert np.array_equal(np.isnan(u),np.isnan(z))
  err=np.nanmax(abs(u-z))
  print(k,err);assert err<.0001
  check.append([k,np.isfinite(u).sum(),err])
 write('point_compare',check,'signal finite maximum_difference')
 loaded=(col(155)>=1200)&(col(262)>=10000)
 off=(abs(col(155))<50)&(abs(col(262))<10)&(abs(col(263))<10)
 valid=m.usable.to_numpy()
 flag=pd.read_csv('reports/inspection_20261227/live/seconds_all_mean_fields.csv').set_index('field')
 rows=[]
 for k in [47,157,162,208,209,475,476,477,478,479,480,486,487,270,279]:
  u=v[:,fields.index('P%d'%k)+1]
  rows.append([k,len(u),np.isfinite(u).sum(),np.isfinite(u[loaded]).sum(),np.isfinite(u[valid]).sum(),79830916-int(flag.loc['P%d_mean'%k,'nulls'])])
 write('availability',rows,'signal minute_total finite loaded_finite screened_finite seconds_nonnull')
 measures=[]
 def stats(tag,u,b):
  z=u[b&np.isfinite(u)];measures.append([tag,b.sum(),len(z),*np.quantile(z,[.05,.5,.95]),np.median(abs(z)),np.quantile(abs(z),.95)])
 for label,b in [('stopped',off),('loaded',loaded),('screened',valid)]:
  stats('compressor_'+label,col(60)*1000,b)
  stats('filter_'+label,col(66),b)
 temp=np.column_stack([col(i) for i in [220,221,222,223,224,227,228,229]])
 for label,b in [('loaded',loaded),('screened',valid)]:
  stats('aggregate_minus_mean_'+label,col(279)-temp.mean(1),b)
  stats('intake_difference_'+label,col(90)-col(94),b)
  stats('aggregate_minus_intake_'+label,col(270)-(col(90)+col(94))/2,b)
  stats('power_speed_'+label,col(263),b)
  stats('inlet_correction_'+label,col(262)/np.sqrt((273.15+(col(90)+col(94))/2)/288.15)-col(262),b)
 write('units',measures,'quantity candidates finite q05 median q95 median_abs p95_abs')
 mask=loaded&np.isfinite(temp).all(1)&np.isfinite(col(279))
 diff=abs(col(279)-temp.mean(1));bad=mask&(diff>1)
 probes=[]
 for i in range(8):
  other=np.delete(temp,i,axis=1).mean(1)
  gap=abs(col(279)-other)
  probes.append([i+1,mask.sum(),bad.sum(),np.median(diff[bad]),np.median(gap[bad]),(gap[bad]<.1).mean(),np.median(abs(temp[valid,i]-other[valid])),np.quantile(abs(temp[valid,i]-other[valid]),.95)])
 write('leave_probe',probes,'probe complete_loaded large_disagreement median_all_error median_excluding_error within_tenth median_abs_contrast p95_abs_contrast')
 print('complete')
if __name__=='__main__':audit()

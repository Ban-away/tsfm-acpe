from base32 import *
import json
def main():
 h=lock('quality')
 root=Path('runs/minute_v1');key=json.load(open(root/'fields.json'))
 a=np.memmap(root/'minute.dat',dtype='<f8',mode='r').reshape(-1,len(key))
 it=np.argsort(a[:,key.index('time')]);t=a[it,key.index('time')].astype(int)
 m=pd.read_pickle('runs/sec_v4/minmask.pkl')
 assert np.array_equal(t+28800,m.index.to_numpy(dtype='datetime64[s]').astype(int))
 x=a[:,[key.index('P%d_mean'%k) for k in (220,221,222,223,224,227,228,229,279,155,262,263)]][it]
 yr=m.index.year.to_numpy()
 inload=(x[:,9]>1000)&(x[:,10]>5000)&(x[:,11]>7000)&(x[:,8]>200)&np.isfinite(x).all(1)
 out=inload&(abs(x[:,:8].mean(1)-x[:,8])>1)
 change=(x[:,0]!=np.roll(x[:,0],1))|np.r_[True,np.diff(t)!=60]
 j=np.arange(len(t));rep=j-np.maximum.accumulate(j*change)+1
 other=x[:,1:8].mean(1)
 ok=out&(abs(other-x[:,8])<.1)
 slow=ok&(rep>=15)
 z=[];quality=[]
 for k in np.unique(yr):
  b=yr==k;q=ok&b
  z.append([k,sum(inload&b),sum(out&b),sum(q),sum(slow&b),sum(out&b&m.usable.values),sum((rep>=15)&inload&b)])
  if sum(q):
   gap=x[q,0]-other[q]
   quality.append([k,sum(q),len(np.unique(x[q,0])),*np.quantile(gap,[.01,.50,.99]),np.std(other[q])])
 write('minute',z,'year loaded inconsistent near_seven also_flat retained flat_all')
 write('shape',quality,'year affected unique_first q01_gap median_gap q99_gap other_sd')
 print(z,quality)
if __name__=='__main__':main()

"""Independent reconstruction from the time-sorted archive. Read-only sources."""
from common31 import *
import json
def main():
 h=lock('preprocessing')
 A=Path('runs/minute_v1');key=json.load(open(A/'fields.json'))
 src=np.memmap(A/'minute.dat',dtype='<f8',mode='r').reshape(-1,len(key))
 order=np.argsort(src[:,key.index('time')]);t=src[order,key.index('time')].astype(np.int64)
 assert np.all(t%60==0) and np.all(np.diff(t)>0)
 m=pd.read_pickle('runs/sec_v4/minmask.pkl')
 assert np.array_equal(t+28800,m.index.to_numpy(dtype='datetime64[s]').astype(int))
 gap=np.r_[True,np.diff(t)!=60]
 def read(k,method='mean'):return src[order,key.index('P%d_%s'%(k,method))]
 power,N,shaft,pressure,combined,ambient,ta,tb=[read(k) for k in (155,262,263,60,279,66,90,94)]
 Y=np.stack([read(k) for k in (220,221,222,223,224,227,228,229)],1)
 mean=Y.mean(1);cnt=read(279,'count')
 def repeat(x):
  change=(x!=np.roll(x,1))|gap
  return np.arange(len(t))-np.maximum.accumulate(np.arange(len(t))*change)+1
 inlet=np.maximum(repeat(ta),repeat(tb))
 same=np.max([repeat(y) for y in Y.T],0)
 counts=(cnt==read(155,'count'))&(cnt==read(60,'count'))&(cnt==read(262,'count'))
 tests={'power':power>1000,'response':(N>5000)&(shaft>7000)&(pressure>.1)&(combined>200),
 'counts':counts&(cnt>=1000),'range':(ambient>=85)&(ambient<=110)&(ta>=0)&(ta<=55)&(tb>=0)&(tb<=55),
 'inlet':abs(ta-tb)<=2,'flat_in':inlet<15,'present':np.isfinite(Y).all(1),'flat_ex':same<15,'consistent':abs(mean-combined)<=1}
 stages=[];u=np.ones(len(t),bool);i=0
 for name,r in tests.items():
  i+=1;stages.append([i,name,len(t),sum(~r),sum(u&~r),sum(u&r)]);u&=r
 assert np.array_equal(u,m.usable.values)
 assert np.array_equal((gap|~u).cumsum(),m.segment.values)
 write('screen',stages,'order_number criterion total individual_excluded additional kept')
 C=pd.read_csv('reports/sec_v1/coverage.csv')
 assert C.missing.sum()==C.extra.sum()==C.subsec.sum()==0 and C['count'].sum()==C.unique.sum()==79830916 and C.minutes.sum()==len(u)
 write('seconds_census',[[len(t),gap.sum()-1,C['count'].sum(),C.full.sum(),len(u)-C.full.sum(),C.full.sum()/len(t),np.sum(u)]],'minutes breaks seconds full partial fraction usable')
 c=np.load('runs/sec_v5/base.npz');x=c['x'];y=c['y'];extra=np.isfinite(x).all(1)&np.isfinite(y).all(1)
 assert np.allclose(Y,y[:,3:]+y[:,:1],equal_nan=True) or np.allclose(Y[u],(y[:,3:]+y[:,:1])[u])
 z=np.arange(len(t))
 def coverage(sel):
  start=np.maximum.accumulate(z*(gap|~(sel&extra)))
  # Same strict history rule as sec_v5/prepare.py
  q=np.flatnonzero((z-start>=64)&((t//60)%5==0))
  sizes=np.diff(np.r_[0,np.flatnonzero(np.diff(q)!=5)+1,len(q)])
  return q,len(sizes),sum(sizes>=300),sum(sizes[sizes>=300]//6)
 q,n,l,P=coverage(u);assert np.array_equal(c['q'],q) and (len(q),n,l,P)==(222135,190,75,35917)
 rows=[];sens=[]
 for name,w in [('standard',{}),('inlet1',{'inlet':abs(ta-tb)<=1}),('inlet3',{'inlet':abs(ta-tb)<=3}),('mean05',{'consistent':abs(mean-combined)<=.5}),('mean2',{'consistent':abs(mean-combined)<=2}),('flat10',{'flat_in':inlet<10,'flat_ex':same<10}),('flat30',{'flat_in':inlet<30,'flat_ex':same<30}),('count500',{'counts':counts&(cnt>=500)}),('count2000',{'counts':counts&(cnt>=2000)}),('no_mean',{'consistent':np.ones_like(u)})]:
  v=np.logical_and.reduce(list((tests|w).values()));idx,N0,L0,points=coverage(v)
  rows.append([name,sum(v),sum(v&~u),sum(u&~v),len(idx),N0,L0,points])
 write('sweep',rows,'rule minutes additional lost endpoints runs long_runs half_hours')
 # Counterfactual consistency check only. No acquisition-chain model for the independently reported aggregate.
 for amp in (1,2,4,8):
  for tag,n in [('single',1),('common',8)]:
   for direction in (-1,1):
    for track in ('fixed','follows_mean'):
     val=direction*amp*n/8;delta=val if track=='follows_mean' else 0
     fail=np.sum(u&(abs(mean+val-combined-delta)>1+1.e-10))
     sens.append([tag,amp,direction,track,u.sum(),fail,fail/u.sum()])
 write('screen_shift',sens,'type amp direction aggregate usable excluded fraction')
 # Mean-centered seven inputs exactly recover the held-out residual. True leave-one-out has no such path.
 good=np.flatnonzero(u)[::53];T=Y[good];rows=[]
 for i in range(8):
  j=np.arange(8)!=i
  d=T-T.mean(1,keepdims=True)
  probe=T.copy();probe[:,i]+=2
  local=probe-probe.mean(1,keepdims=True)
  left=T[:,j];right=probe[:,j]
  rows.append([i+1,len(T),np.max(abs(d[:,i]+d[:,j].sum(1))),np.mean(abs(local[:,j]-d[:,j])),np.max(abs((left-left.mean(1,keepdims=True))-(right-right.mean(1,keepdims=True))))])
 write('leaveout',rows,'probe samples reconstruction leakage corrected')
 print('COMPLETE preprocessing')
if __name__=='__main__':main()

"""Re-attach setpoint, fuel delivery, guide vane feedback and shaft speed. Do not change the sample."""
from common45 import *
import json
def main():
 guard=lock('read')
 start=np.load(O/'bench.npz')['start'];n=len(start)
 d=data();g=d['g']
 m=json.loads(Path('runs/sec_v4/earlier.json').read_text())['cols']
 assert m[:10]==['P6','P155','P86','P487','P262','P60','P90','P94','P66','P263']
 end=start+415;seen=np.zeros(n,int)
 # Setpoint, fuel, vane, low spool PT, ambient temperature, measured pressure at filter, speed, discharge pressure, temperature.
 W=np.zeros((n,416,9));err=0.
 y=np.load(O/'bench.npz')['truth']
 suffix=None
 for path in sorted(Path('runs/s23_codex/monthly').glob('??????.npy')):
  a=np.load(path,mmap_mode='r')
  pick=np.flatnonzero((end>=a[0,0])&(end<=a[-1,0]))
  if not len(pick):
   suffix=np.array(a[-420:]);continue
  x=np.concatenate([suffix,a]) if suffix is not None else a
  suffix=np.array(x[-420:]);t=x[:,0]
  for z in range(0,len(pick),192):
   j=pick[z:z+192]
   ix=np.searchsorted(t,start[j])
   dt=np.arange(416)
   v=x[ix[:,None]+dt]
   assert np.isfinite(v).all() and (v[:,:,0]==start[j,None]+dt).all()
   T=v[:,:,7:9].mean(2);u=np.stack([v[:,:,2],v[:,:,5]/np.sqrt((T+273.15)/288.15),v[:,:,6]*1000,v[:,:,-8:].mean(2)],2)
   W[j]=np.concatenate([v[:,:,[1,3,4,10]],T[:,:,None],v[:,:,9:10],u[:,:,1:]],axis=2)
   u-=u[:,312:320].mean(1,keepdims=True)
   err=max(err,abs(u[:,320:,1:]-y[j]).max())
   u[:,320:,1:]=0
   assert np.array_equal(u.astype('f'),d['x'][j])
   seen[j]+=1
 assert np.all(seen==1) and err<1.e-9
 assert np.array_equal(W[d['first']][d['inv']],W)
 W=W[:,288:];u=W[:,24:32].mean(1);X=W[:,32:]-u[:,None];prior=W[:,:32]-u[:,None]
 save('aux',aux=X,early=prior,ini=u)
 write('rebuild',[[len(g),len(np.unique(start)),min(seen),max(seen),err]],'windows unique min_seen max_seen max_error')
 print('read complete')
if __name__=='__main__':main()

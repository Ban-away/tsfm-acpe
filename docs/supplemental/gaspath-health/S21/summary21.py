from evaluate21 import *
from trials21 import base
def weights(d,j):
 prev,q=base(d,j);out={}
 for k in ['bounded','strict','frozen','tiny','randB','cap10','cap40']:
  z=[]
  for i,s in enumerate(seeds):
   rd=i+1 if k=='randB' else 0
   mode='bounded' if k in ['randB','cap10','cap40'] else k
   with np.load(R/f'B{rd}_{mode}_{s}.npz') as u:
    assert np.array_equal(u['j'],j)
    z.append(u[('w'+k[-2:]) if k.startswith('cap') else 'w20'].astype(float))
  out[k]=np.mean(z,0)
 out['uniform20']=np.ones_like(q)*.2/48
 out['kernel20']=q*.2
 for k,alpha in [('zeroKernel',0),('signedKernel',.2)]:
  w=transform(q)+alpha/48;maxs=abs(w[:,::-1].cumsum(1)).max(1)
  out[k]=w*(.2/np.maximum(maxs,.2))[:,None]
 return prev,out
def build():
 lock=guard('bounded_eval')
 d=load();j,raw,play=get(d)
 tr=dict(np.load(R/'trials.npz'));ix=np.searchsorted(j,tr['j'])
 prev,w=weights(d,j);st=[];cache('Bweights',**w)
 for k,x in w.items():
  b=d['err'][prev];raw[k]=(x*b).sum(1)
  suffix=x[:,::-1].cumsum(1)
  cap={'cap10':.1,'cap40':.4}.get(k,.2)
  assert abs(suffix).max()<cap+2e-6
  play[k]={amp:(x[ix]*(b[ix]+amp*tr['p'][:,:48])).sum(1) for amp in amps}
  v=tr['p'][:,-1];gain=(play[k][2]-raw[k][ix])/2
  mask=v>0
  retain=1-gain[mask]/v[mask]
  assert retain.min()>1-cap-2e-6 and np.max(abs(gain[~mask]))<2*cap+2e-6
  st.append([k,cap,np.max(abs(suffix)),np.mean(x.sum(1)),np.mean(abs(suffix[:,-1])),np.median(abs(suffix).max(1)),np.min(retain),np.max(retain),np.max(abs(gain[~mask]))])
 write('protection',st,'method budget max_suffix mean_sum abs_sum median_max_suffix min_retained max_retained max_after')
 evaluate(d,j,raw,play,pre='B')
if __name__=='__main__':build()

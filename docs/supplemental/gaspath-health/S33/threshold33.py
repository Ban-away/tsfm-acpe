"""Extra sensitivity to calibration composition. Resample complete segments."""
from slow33 import *
def main():
 lock=(R/'threshold.lock').open('a')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 x,G,g,a,p,j,models,Q,use,threshold,ng,t0=prepare()
 start=np.concatenate([t0[k]+np.arange(32,ng[k]-33,34) for k in G if p[t0[k]]!=0])
 ix=start[:,None]+np.arange(34)
 cal=p[start]==1;te=p[start]==2
 assert (sum(cal),sum(te))==(85,205) and np.all(g[ix]==g[start,None])
 gc=g[start[cal]];gp=g[start[te]]
 def mat(labels):
  _,i,n=np.unique(labels,return_inverse=True,return_counts=True)
  return np.eye(len(n))[i].T/n[:,None]
 C=mat(gc);P=mat(gp)
 assert (len(C),len(P))==(12,25)
 rng=np.random.default_rng(433)
 wc=np.vstack([np.ones(12)/12,(1-np.eye(12))/11,rng.multinomial(12,np.ones(12)/12,size=5000)/12])@C
 wp=np.vstack([np.ones((13,25))/25,rng.multinomial(25,np.ones(25)/25,size=5000)/25])@P
 assert np.allclose(wp.sum(1),1) and np.allclose(wc.sum(1),1)
 def drift(i):
  minute=x['minute'][i]-x['minute'][start[te]].reshape((sum(te),)+(1,)*(i.ndim-1))
  return np.clip((minute[...,None]+np.arange(64)+.5)/1440,0,1).mean(-1)
 rows=[];dif=[];cache={}
 replay=pd.read_csv(D/'slow_replay.csv')
 def stats(y):
  return [y[0],y[1:13].min(),y[1:13].max(),*np.quantile(y[13:],[.025,.975])]
 for k in ['level','matched','equal']:
  win,lag,w,z=models[k]
  u=np.searchsorted(j,ix[:,:,None]+np.arange(-1,1))
  signal=z[u];bg=abs(sign(signal)).max(1)
  assert np.allclose(sign(signal),Q[k][np.searchsorted(use,ix)])
  order=np.argsort(bg[cal])
  cuts=bg[cal][order][np.argmax(wc[:,order].cumsum(1)>=.90-1.e-12,axis=1)]
  values,ids=np.unique(cuts,return_inverse=True)
  values=values[:,None]
  quiet=bg[te]<=values
  def reduce(y):return (wp*y[ids]).sum(1)
  background=reduce(~quiet)
  idx=ix[te,:,None]+np.arange(-1,1)
  delta=drift(idx[:,:,:,None]-np.arange(win)).mean(-1)
  if lag:
   old=drift(idx[:,:,:,None]-lag-np.arange(10))
   delta-=(old*w[u[te]]).sum(-1)
  for amp in [.5,1.,2.]:
   success=np.zeros_like(background)
   for direction in [-1,1]:
    signed=sign(signal[te]+direction*amp*delta)*direction
    first=(abs(signed)>values[:,:,None]).argmax(2)
    good=signed[np.arange(sum(te))[None,:],first]>values
    success+=.5*reduce(quiet&good)
   known=replay.query("method==@k and amp==@amp and rule=='episode' and ramp_h==24")
   vec={'cut':cuts,'background':background,'response':success}
   cache[k,amp]=vec
   for label,v in vec.items():
    assert abs(known[label].item()-v[0])<1e-8
    rows.append([k,amp,label,*stats(v)])
    if k!='level':dif.append([k,'level',amp,label,*stats(v-cache['level',amp][label])])
 fields='amplitude metric point omit_min omit_max joint_low joint_high'
 write('threshold',rows,'method '+fields)
 write('threshold_diff',dif,'method control '+fields)
if __name__=='__main__':main()

"""Paired segment bootstrap for two-sided peak discrimination at 24 h."""
from slow33 import *
def main():
 h=(R/'slow_rank.lock').open('a');fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
 x,G,g,a,p,j,models,Q,use,threshold,ng,t0=prepare()
 start=np.concatenate([t0[k]+np.arange(32,ng[k]-34+1,34) for k in G if p[t0[k]]==2])
 ix=start[:,None]+np.arange(34)
 gp=g[start];n=len(np.unique(gp))
 _,b,c=np.unique(gp,return_inverse=True,return_counts=True)
 M=np.eye(n)[b].T/c[:,None]
 rng=np.random.default_rng(202633)
 W=rng.multinomial(n,np.ones(n)/n,size=5000)/n
 rank=pd.read_csv(D/'slow_rank.csv');errors=[];rows=[]
 for amp in [.5,1.,2.]:
  dist={}
  for k in ['level','matched','equal','local4lag12','linear','random']:
   win,lag,w,z=models[k]
   idx=ix[:,:,None]+np.arange(-1,1);u=np.searchsorted(j,idx)
   signal=z[u];bg=abs(sign(signal)).max(1)
   def drift(i):
    minute=x['minute'][i]-x['minute'][start].reshape((len(start),)+(1,)*(i.ndim-1))
    return np.clip((minute[...,None]+np.arange(64)+.5)/1440,0,1).mean(-1)
   delta=drift(idx[:,:,:,None]-np.arange(win)).mean(-1)
   if lag:
    old=drift(idx[:,:,:,None]-lag-np.arange(10))
    delta-=(old*w[u]).sum(-1)
   else:assert np.all(a[start]>=32)
   A=np.zeros((n,n))
   for direction in [-1,1]:
    pos=abs(sign(signal+direction*amp*delta)).max(1)
    A+=.5*(M@(.5+.5*np.sign(pos[:,None]-bg[None,:]))@M.T)
   if k in ['level','matched','equal','local4lag12']:
    old=rank.query("method==@k and amp==@amp").absolute_both.item()
    errors.append(abs(old-A.mean()))
   dist[k]=A
  for k,ctrl in [('matched','level'),('matched','equal'),('matched','linear'),('matched','random'),('local4lag12','level')]:
   d=dist[k]-dist[ctrl]
   band=np.quantile(((W@d)*W).sum(1),[.025,.975])
   rows.append([k,ctrl,amp,len(start),n,dist[k].mean(),dist[ctrl].mean(),d.mean(),*band])
 assert max(errors)<1e-7
 write('slow_rank_pair',rows,'method control amplitude starts runs area control_area delta low high')
 print('complete',max(errors))
if __name__=='__main__':main()

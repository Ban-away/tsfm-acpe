"""Additional descriptive audit of the actual background over matching 72-hour spans."""
from replay30 import *
from thermal30 import extension
from itertools import chain
def run(a,k):
 return np.lib.stride_tricks.sliding_window_view(a,k,axis=-1).all(-1).any(-1)
def main():
 lock=guard('risk');d=data();x=Design(d);ii,g,p,h=x.rows[72]
 assert len(ii)==30 and len(np.unique(g))==16
 sign=np.array([-1.,1.])[:,None,None]
 rows=[];lines=[]
 for name,b,w in chain(methods(d,x.j),extension(d,x.j)):
  if name not in ('split','odd','fixed','rolling','old_bounded','old_strict','dridge','odd_only','old_zeroKernel','smallnet'):continue
  y=x.raw(b,w);z=x.score(y);q=x.cutoff(z);eff=p-(w[ii]*h).sum(-1);orig=z[ii]
  score=consecutive(y[ii][None]+sign*2*eff,np.broadcast_to(y[ii[:,0]-1],(2,len(ii))))
  good=(sign*score>q)&(abs(orig)[None]<=q)
  for ix,(a,b1) in enumerate(((0,144),(144,288))):
   o=orig[:,a:b1];s=good[:,:,a:b1];clean=(abs(o)<=q).all(1);cumulative=(abs(orig[:,:b1])<=q).all(1)
   for k in (1,6,12,24):
    before=run(o>q,k)|run(o<-q,k);pos=run(s,k)
    v=by(np.column_stack([before,clean,cumulative,pos.mean(0),pos.all(0),clean*pos.mean(0),cumulative*pos.mean(0),cumulative*pos.all(0)]),g).mean(0)
    rows.append([name,('ramp','hold')[ix],k,len(np.unique(g)),len(ii),*v])
  if name in ('odd','rolling','old_bounded','old_strict','split'):
   for u,(r,t) in enumerate(zip(by(eff,g).mean(0),by(innovation(eff),g).mean(0))):
    lines.append([name,(u+1)*.5,p[u],r,t])
 write('risk',rows,'method phase endpoints runs trajectories bg_run quiet_phase quiet_total new_run new_both quiet_new totalquiet_new totalquiet_both')
 write('profile',lines,'method hour input monitored tracked')
if __name__=='__main__':main()

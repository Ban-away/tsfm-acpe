"""Cross-channel checks and clock-lag differences. No temperature as a predictor."""
from slow33 import *
def robust2(A,y,b,p):
 d=A.shape[1];pen=np.eye(d)*p;w=b
 for _ in range(10):
  M=A.T*w;r=np.linalg.solve(M@A+pen,M@y)
  w=b*np.minimum(1,.3/np.maximum(abs(y-A@r),1e-10))
 return r
def main():
 h=(R/'slow_add.lock').open('a');fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
 x,G,g,a,p,j,models,Q,use,threshold,ng,t0=prepare()
 c=np.load('runs/sec_v5/base.npz');ix=x['minute'][:,None]+np.arange(64)
 Y=c['y'][ix];X=c['x'][ix];A=c['aux'][ix]
 assert np.isfinite(Y).all() and np.isfinite(X).all() and np.isfinite(A[:,:,:2]).all()
 assert np.allclose(Y[:,:,0].mean(1),x['raw'])
 N=Y[:,:,1]/np.sqrt((X[:,:,2]+273.15)/288.15)
 F=np.column_stack([X[:,:,1:].mean(1),N.mean(1),Y[:,:,2].mean(1),A[:,:,:2].mean(1)])
 v=np.load('runs/s31_codex/estimates.npz')
 tr=p[j]==0;weights=wt(g[j[tr]])
 source={'plain':x['y']-v['plain'],'raw':x['y'],'random':x['y']-v['random']}
 bank={};checks=[];before=[]
 for lag,k in [(22,4),(22,1),(22,8),(12,4),(18,4)]:
  def diff(z):
   zz=np.cumsum(np.vstack([np.zeros((1,z.shape[1])),z]),axis=0)
   return ((zz[j+1]-zz[j+1-k])-(zz[j+1-lag]-zz[j+1-lag-k]))/k
  assert np.all(g[j]==g[j-lag-k+1])
  Z=diff(F);sd=np.sqrt(weights@(Z[tr]**2))
  assert np.min(sd)>0
  W=Z/sd
  for name,y in source.items():
   r=diff(y[:,None])[:,0]
   if name!='plain' and (k,lag)!=(4,22):continue
   tag0=name+str(lag)+'w'+str(k)
   bank[tag0]=(k,lag,r)
   if (k,lag)!=(4,22):continue
   for mode,cols in [('boundary',[0,1,2]),('shaft',[0,1,2,3,4]),('valve',[0,1,2,5,6]),('all',[0,1,2,3,4,5,6])]:
    if name=='random' and mode!='all':continue
    for penalty in ([.001,.01,.1] if mode=='all' else [.01]):
     tag=tag0+'_'+mode+str(round(1000*penalty))
     U=W[:,cols];coef=robust2(U[tr],r[tr],weights,penalty)
     pred=U@coef;resid=r-pred
     bank[tag]=(k,lag,resid)
     if mode=='all' and penalty==.01:
      # Minimal norm movement of the four normalized companion channels giving a +1 C projection.
      b=coef[3:];u=b/(b@b)
      for q in [0,.5,1.]:
       moved=U.copy();moved[:,3:]+=q*u
       gap=(r+1-moved@coef)-resid
       assert np.max(abs(gap-(1-q)))<1e-7
       checks.append([tag,q,np.linalg.norm(q*u),gap.min(),gap.max()])
 col=np.searchsorted(j,use[:,None]+np.arange(-1,1))
 scores={k:sign(v[2][col]) for k,v in bank.items()};cal=p[use]==1;te=p[use]==2;gc=g[use[cal]]
 wtcal=wt(gc);cut={k:wq(abs(u[cal]),wtcal,.99) for k,u in scores.items()}
 for key,z in scores.items():
  b=te;gr=g[use[b]]
  before.append([key,len(gr),len(set(gr)),cut[key],*avg(np.column_stack([abs(z[b]),abs(z[b])>cut[key],abs(z[b])>threshold['level']]),gr).mean(0)])
 rows=[];diffs=[];gains=[];control=[]
 for ramp in [24,6,48,72]:
  L=int(np.ceil(((ramp+12)*60+1)/65))
  start=np.concatenate([t0[k]+np.arange(32,ng[k]-L+1,L) for k in G])
  anchor=start[:,None]+np.arange(L)
  assert np.all(g[anchor]==g[start,None]) and np.all(np.diff(start)>=L)
  keep=p[start]==2;cal=p[start]==1
  ix=anchor[keep]
  gp=g[start[keep]];gc=g[start[cal]]
  ids=np.searchsorted(use,anchor)
  assert np.array_equal(use[ids],anchor)
  ids2=np.searchsorted(j,ix[:,:,None]+np.arange(-1,1))
  assert np.array_equal(j[ids2],ix[:,:,None]+np.arange(-1,1))
  times=np.arange(L)*65+64
  plateau=np.flatnonzero((times-64)>=ramp*60)[0]
  assert np.all(x['minute'][anchor]-x['minute'][start,None]==times-64)
  iinput=np.arange(-40,L)
  profile=np.clip((iinput[:,None]*65+np.arange(64)+.5)/(ramp*60),0,1).mean(1)
  u=np.arange(L)[:,None]+np.arange(-1,1)+40
  wtpost=wt(gp);table={}
  for key,(width,lag,z) in bank.items():
   vals=scores[key][ids];orig=vals[keep]
   y=z[ids2];assert np.allclose(sign(y),orig)
   now=profile[u[:,:,None]-np.arange(width)].mean(2)
   old=profile[u[:,:,None]-lag-np.arange(width)].mean(2)
   gain=now-old
   assert min(gain.ravel())>=-1e-7 and max(gain.ravel())<=1.000001
   gains.append([key,ramp,gain[plateau,1],gain[-1,1],gain[:,1].max()])
   rules=[('position',cut[key]),('shared',threshold['level'])]
   if ramp==24:
    cutb=wq(abs(vals[cal]).max(1),wt(gc),.90)
    rules.append(('episode',cutb))
    control.append([key,len(gc),len(set(gc)),cutb,wt(gc)@(abs(vals[cal]).max(1)>cutb)])
   for rule,b in rules:
    quiet=abs(orig).max(1)<=b
    for amp in [.5,1.,2.]:
     observed=[]
     for sgn in [-1,1]:
      zz=sign(y+sgn*amp*gain)
      fired=abs(zz)>b
      first=fired.argmax(1);v=zz[np.arange(len(zz)),first]
      ok=quiet&(sgn*v>b)
      wrong=quiet&(sgn*v< -b)
      assert np.all((ok|wrong)==(quiet&fired.any(1)))
      observed.append(np.column_stack([ok,wrong,ok&(times[first]<=12*60),ok&(times[first]<=24*60),times[first]/60]))
     lo,hi=observed;pair=np.column_stack([~quiet,lo[:,0],hi[:,0],.5*lo[:,0]+.5*hi[:,0],lo[:,0]*hi[:,0],.5*lo[:,1]+.5*hi[:,1],.5*lo[:,2]+.5*hi[:,2],.5*lo[:,3]+.5*hi[:,3]])
     h0=avg(pair,gp)
     t=np.r_[lo[:,4],hi[:,4]];ww=np.tile(wtpost,2);hit=np.r_[lo[:,0],hi[:,0]]>0
     med=wq(t[hit],ww[hit],.5) if hit.any() else -1.
     rows.append([key,ramp,amp,rule,len(gp),len(set(gp)),b,*h0.mean(0),sum(hit),med])
     table[key,rule,amp]=h0
  for (key,rule,amp),z in table.items():
   if key!='plain22w4_all10':continue
   for ctrl in ['plain22w4','plain22w4_boundary10','plain22w4_shaft10','plain22w4_valve10','raw22w4_all10','random22w4_all10']:
    for idx,what in [(0,'background'),(3,'response'),(4,'both'),(7,'by24')]:
     d=(z-table[(ctrl,rule,amp)])[:,idx]
     diffs.append([key,ctrl,ramp,amp,rule,what,len(d),sum(d>0),d.mean(),*ci(d)])
 write('slow_other',rows,'method ramp_h amp rule starts runs cut background minus plus response both wrong by12 by24 hits delay_h')
 write('slow_other_pair',diffs,'method control ramp_h amp rule metric runs higher delta low high')
 write('slow_other_gain',gains,'method ramp_h plateau_start plateau_end peak')
 write('slow_other_bg',before,'method positions runs cut mean_score fraction shared_fraction')
 write('slow_other_episode',control,'method cal_starts cal_runs cut cal_background')
 write('slow_confound',checks,'method projection joint_norm minimum maximum')
 print('COMPLETE',len(rows))
if __name__=='__main__':main()

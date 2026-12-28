"""Ridge covariance matching for local difference trajectories. No GPU."""
from slow33 import *
from scipy.optimize import minimize
def auc(pos,neg,w):
 u=np.sign(pos[:,None]-neg[None,:])
 return .5+.5*w@(u@w)
def main():
 h=(R/'slow_shape.lock').open('a');fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
 x,G,g,a,p,j,models,Q,use,threshold,ng,t0=prepare()
 v=np.load('runs/s31_codex/estimates.npz');tr=p[j]==0;weights=wt(g[j[tr]])
 source={'plain':x['y']-v['plain'],'raw':x['y'],'random':x['y']-v['random']}
 # Unit-amplitude history at the instant when the 24 h ramp reaches the plateau.
 profile=np.clip(1+(np.arange(64)-63.5-np.arange(32)[:,None]*65)/1440,0,1).mean(1)
 d=profile[0]-profile[1:]
 bank={};check=[];cs=[]
 for name,y in source.items():
  F=y[j,None]-y[j[:,None]-np.arange(1,32)]
  H=(F[tr].T*weights)@F[tr]
  for reg in [.01,.1,1.]:
   B=H+np.eye(len(d))*reg*np.diag(H).mean()
   u=np.linalg.solve(B,d);u/=u@d
   tag=name+str(round(reg*100))
   opt=minimize(lambda a:a@B@a,np.ones(31)/d.sum(),jac=lambda a:2*B@a,method='SLSQP',constraints={'type':'eq','fun':lambda a:a@d-1,'jac':lambda a:d},bounds=[(0,None)]*31,options={'ftol':1e-10,'maxiter':1000})
   assert opt.success and min(opt.x)>=0 and abs(opt.x@d-1)<1e-6
   for mode,b in [('free',u),('positive',opt.x/opt.x.sum())]:
    key=tag+mode
    bank[key]=b,F@b;cs.extend([[key,i+1,z] for i,z in enumerate(b)])
    check.append([key,b.sum(),b@d,np.sqrt(b@H@b),min(b),max(b)])
  if name=='plain':
   for key,b in [('uniform',np.ones(31)/31),('end',np.eye(31)[21])]:bank[key]=b,F@b
 # Same held-out windows as earlier. Reuse earlier predictions as exact checks.
 models={k:models[k] for k in ['level','matched','equal','local4lag12']}
 col=np.searchsorted(j,use[:,None]+np.arange(-1,1))
 scores={k:sign(v[1][col]) for k,v in bank.items()};scores.update({k:Q[k] for k in models})
 cal=p[use]==1;te=p[use]==2;gc=g[use[cal]]
 wtcal=wt(gc);cut={k:wq(abs(u[cal]),wtcal,.99) for k,u in scores.items()}
 rows=[];diffs=[];gains=[];control=[];rank=[];null=[]
 prior=pd.read_csv(D/'slow_replay.csv')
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
  times=np.arange(L)*65+64;plateau=np.flatnonzero((times-64)>=ramp*60)[0]
  iinput=np.arange(-40,L)
  profile=np.clip((iinput[:,None]*65+np.arange(64)+.5)/(ramp*60),0,1).mean(1)
  u=np.arange(L)[:,None]+np.arange(-1,1)+40
  wtpost=wt(gp);table={}
  for key in scores:
   vals=scores[key][ids];orig=vals[keep]
   if key in bank:
    b,z=bank[key];y=z[ids2]
    gain=np.broadcast_to((profile[u][:,:,None]-profile[u[:,:,None]-np.arange(1,32)])@b,y.shape)
   else:
    h0,lag,w,z=models[key];y=z[ids2]
    now=profile[u[:,:,None]-np.arange(h0)].mean(2)
    if lag:
     old=(profile[u[:,:,None]-lag-np.arange(10)][None,:,:,:]*w[ids2]).sum(-1)
     gain=now[None]-old
    else:gain=np.broadcast_to(now[None],y.shape)
   assert np.allclose(sign(y),orig)
   if 'free' not in key:assert min(gain.ravel())>=-1e-7 and max(gain.ravel())<1.000001
   gains.append([key,ramp,wtpost@gain[:,plateau,1],wtpost@gain[:,-1,1],min(gain.ravel()),max(gain.ravel())])
   rules=[('position',cut[key]),('shared',threshold['level'])]
   if ramp==24:
    cutb=wq(abs(vals[cal]).max(1),wt(gc),.90)
    rules.append(('episode',cutb))
    control.append([key,len(gc),len(set(gc)),cutb,wt(gc)@(abs(vals[cal]).max(1)>cutb)])
   for amp in [.5,1.,2.]:
    neg=sign(y-amp*gain);pos=sign(y+amp*gain)
    bgmax=abs(orig).max(1)
    if ramp==24:
     # Direction known only in this ranking diagnostic; common two-sided background is conservative.
     direct=.5*auc((-neg).max(1),bgmax,wtpost)+.5*auc(pos.max(1),bgmax,wtpost)
     blind=.5*auc(abs(neg).max(1),bgmax,wtpost)+.5*auc(abs(pos).max(1),bgmax,wtpost)
     signed0=.5*auc((-neg).max(1),(-orig).max(1),wtpost)+.5*auc(pos.max(1),orig.max(1),wtpost)
     assert abs(auc(bgmax,bgmax,wtpost)-.5)<1.e-6
     rank.append([key,ramp,amp,direct,blind,signed0])
    for rule,b in rules:
     quiet=bgmax<=b
     observed=[]
     for sgn,zz in [(-1,neg),(1,pos)]:
      fired=abs(zz)>b
      first=fired.argmax(1);v0=zz[np.arange(len(zz)),first]
      ok=quiet&(sgn*v0>b)
      wrong=quiet&(sgn*v0< -b)
      assert np.all((ok|wrong)==(quiet&fired.any(1)))
      observed.append(np.column_stack([ok,wrong,ok&(times[first]<=12*60),ok&(times[first]<=24*60),times[first]/60]))
     lo,hi=observed;pair=np.column_stack([~quiet,lo[:,0],hi[:,0],.5*lo[:,0]+.5*hi[:,0],lo[:,0]*hi[:,0],.5*lo[:,1]+.5*hi[:,1],.5*lo[:,2]+.5*hi[:,2],.5*lo[:,3]+.5*hi[:,3]])
     h0=avg(pair,gp)
     t=np.r_[lo[:,4],hi[:,4]];ww=np.tile(wtpost,2);hit=np.r_[lo[:,0],hi[:,0]]>0
     med=wq(t[hit],ww[hit],.5) if hit.any() else -1.
     rows.append([key,ramp,amp,rule,len(gp),len(set(gp)),b,*h0.mean(0),sum(hit),med])
     table[key,rule,amp]=h0
     if key in models:
      v0=prior.loc[(prior.method==key)&(prior.ramp_h==ramp)&(prior.amp==amp)&(prior.rule==rule)].iloc[0]
      err=abs(np.array(rows[-1][6:],float)-v0.iloc[6:].to_numpy(dtype=float)).max()
      assert err<1e-7;null.append(err)
  for (key,rule,amp),z in table.items():
   if key not in ['plain10positive','plain10free','local4lag12','matched']:continue
   for ctrl in ['level','matched','local4lag12','uniform','raw10positive','random10positive']:
    if key==ctrl:continue
    for idx,what in [(0,'background'),(3,'response'),(4,'both'),(7,'by24')]:
     d=(z-table[(ctrl,rule,amp)])[:,idx]
     diffs.append([key,ctrl,ramp,amp,rule,what,len(d),sum(d>0),d.mean(),*ci(d)])
 write('slow_shape',rows,'method ramp_h amp rule starts runs cut background minus plus response both wrong by12 by24 hits delay_h')
 write('slow_shape_pair',diffs,'method control ramp_h amp rule metric runs higher delta low high')
 write('slow_shape_gain',gains,'method ramp_h plateau_start plateau_end minimum maximum')
 write('slow_shape_episode',control,'method cal_starts cal_runs cut cal_background')
 write('slow_shape_check',check,'method total gain_at_template fitted_rms minimum maximum')
 write('slow_shape_weights',cs,'method lag weight')
 write('slow_rank',rank,'method ramp_h amp known_against_absolute absolute_both known_both')
 write('slow_shape_recheck',[[len(null),max(null)]],'replayed maximum_error')
 print('COMPLETE',len(rows))
if __name__=='__main__':main()

from dual20 import *
def light(a,h,T):
 # Only earlier fit windows, training target: same-segment difference in stable averages.
 z=h[:,-30:,:3].mean(1)
 out={};ids=np.flatnonzero(a[:,3]==0)
 for k in ('linear','quadratic'):
  f=z.copy();f=(f-f[ids].mean(0))/f[ids].std(0)
  if k=='quadratic':f=np.c_[f,f**2,f*np.roll(f,1,1)]
  lhs=[];rhs=[]
  for g in np.unique(a[ids,0]):
   ix=ids[a[ids,0]==g]
   if len(ix)<2:continue
   x0=f[ix]-f[ix].mean(0)
   t0=T[ix].mean(1);t0-=t0.mean()
   lhs.append(x0/len(ix)**.5);rhs.append(t0/len(ix)**.5)
  X=np.vstack(lhs);y=np.concatenate(rhs)
  out[k]=f@np.linalg.solve(X.T@X+.001*np.eye(X.shape[1]),X.T@y)
 return out
def main():
 lock=guard('speed')
 a,h,T=load();ids=np.load(R/'stable.npz')['ids']
 with np.load(R/'trials.npz') as data:idx=data['idx'];ix=data['ix']
 cal=a[idx[:,1],3]==1;te=~cal;g=a[idx[:,1],0]
 c,l=calc(T,idx);p=light(a,h,T)
 for k in ['pre','shortOnly','rand1','rand2','rand3']:
  p[k]=common_model(k,ids)
 y={k:c[:,1,:,0]-(v[idx[:,:2]]-v[idx[:,3,None]]) for k,v in p.items()}
 y['raw']=c[:,1,:,0]
 conf={k:abs(confirm(v[:,None]))[:,0] for k,v in y.items()}
 cuts={k:np.quantile(v[cal],.95,method='higher') for k,v in conf.items()}
 results=[];mae=[];paired=[]
 for k,u in y.items():
  ma=by(abs(u[te,1]),g[te])
  other=by(abs(y['pre'][te,1]),g[te])
  diff=other-ma
  ci=np.quantile(np.random.default_rng(2022).choice(diff,(5000,len(diff))).mean(1),[.025,.975])
  mae.append([k,cuts[k],ma.mean(),len(ma),sum(diff<0),diff.mean(),*ci])
 for width in ('own','pre'):
  for hours in (6,24,48,72,168):
   for sample in ['eligible','week_common']:
    duration=hours*60
    sel=ix[a[idx[ix,1],4]-a[idx[ix,1],1]>=max(duration if sample=='eligible' else 10080,1560)+90]
    if not len(sel):continue
    gt=g[sel];tt=a[idx[sel],4]-a[idx[sel,1],4][:,None]
    progress=np.clip(1+(tt[:,:,None]+np.arange(-29,1))/duration,0,1).mean(2)
    delta=progress[:,:2]-progress[:,3,None]
    for amp in [2,4,8]:
     rates={}
     for k,u in y.items():
      cut=cuts[k] if width=='own' else cuts['pre']
      quiet=conf[k][sel]<=cut
      hit=np.mean([quiet&((sign*u[sel]+amp*delta)>cut).all(1) for sign in [-1,1]],0)
      group=by(hit,gt);rates[k]=group
      results.append([sample,width,hours,amp,k,len(sel),len(group),cut,(conf[k][cal]>cut).mean(),by(conf[k][te]>cut,g[te]).mean(),1-by(quiet,gt).mean(),group.mean(),np.mean(delta[:,1])])
     for k in ['linear','quadratic','shortOnly','random']:
      other=rates[k] if k!='random' else np.mean([rates['rand'+str(t)] for t in (1,2,3)],0)
      d=rates['pre']-other
      ci=np.quantile(np.random.default_rng(2020).choice(d,(5000,len(d))).mean(1),[.025,.975])
      paired.append([sample,width,hours,amp,k,len(d),sum(d>0),d.mean(),*ci])
 write('speed',results,'subset width hours amplitude method windows segments threshold cal_rate late_rate trial_bg success fraction')
 write('speed_pairs',paired,'subset width hours amplitude baseline segments wins delta low high')
 write('stable_error',mae,'model threshold mae segments pre_wins pre_minus_ref low high')
 print('COMPLETE')
if __name__=='__main__':main()

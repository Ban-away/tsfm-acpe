from rank20 import *
amps=[2,4,8,12]
def main():
 lock=guard('monitor')
 a,h,T=load();j,r,d=get();c=a[j,3]==1;m=a[j,3]==2;g=a[j[m],0]
 b=dict(np.load(R/'prior.npz'));errors=dict(np.load(R/'errors.npz'));L=loc(T)
 models=['near','physical','recent','pre','raw','physical_peer','pre_peer']
 cuts={};rows=[];details=[];save={}
 for branch in ('common','local'):
  for k in models:
   e=errors[k]
   y=abs(e[:,0]) if branch=='common' else abs(e[:,1:]).max(1)
   cuts[branch,k]=np.quantile(y[c],.95,method='higher')
   for mode in ['own','fixed']:
    cut=cuts[branch,k] if mode=='own' else np.quantile((abs(errors['physical'][:,0]) if branch=='common' else abs(errors['physical'][:,1:]).max(1))[c],.95,method='higher')
    quiet=y[m]<=cut
    details.append([branch,k,mode,cut,(y[c]>cut).mean(),1-quiet.mean(),1-by(quiet,g).mean()])
    if branch=='common':
     for amp in amps:
      t=np.mean([quiet&(s*e[m,0]+amp>cut) for s in [-1,1]],0)
      q=by(t,g)
      rows.append([branch,k,mode,amp,q.mean(),t.mean(),q.min(),q.max()])
      save[f'{branch}_{k}_{mode}_{amp}']=q
 write('background',details,'branch model mode threshold calibration pooled segment')
 jj=j[m];rr=r[m];U=T[jj];B=L[rr];V=T[rr]
 costs={k:b[k][m] for k in ['physical','pre']}
 sl=np.arange(8)[None,:,None]
 for amp in amps:
  out={(k,mode):[] for k in models for mode in ['own','fixed']}
  for target in range(8):
   for sign in [-1,1]:
    u=U.copy();u[:,target]+=amp*sign
    change=loc(u)-L[jj]
    assert np.max(abs(change[:,target]-amp*sign))<1e-8
    # Recompute the rankings for all eight queries. The target's own selection is invariant.
    p=peer(u,V,rr)
    for k in models:
     obs=errors[k][m,1:]
     if k.endswith('_peer'):
      z=select(costs[k[:-5]][:,None,:]+p,rr[:,None,:])
      trial=loc(u)-np.median(L[z,sl],2)
     else:trial=obs+change
     assert abs(trial[:,target]-obs[:,target]-amp*sign).max()<1.e-8
     for mode in ['own','fixed']:
      cut=cuts['local',k if mode=='own' else 'physical']
      quiet=abs(obs).max(1)<=cut
      correct=quiet&(trial[:,target]*sign>cut)&((abs(trial)>cut).sum(1)==1)
      out[k,mode].append(correct)
  for (k,mode),v in out.items():
   t=np.mean(v,0);q=by(t,g)
   rows.append(['local',k,mode,amp,q.mean(),t.mean(),q.min(),q.max()])
   save[f'local_{k}_{mode}_{amp}']=q
  print('complete amplitude',amp)
 write('response',rows,'branch model mode amplitude success pooled min_segment max_segment')
 cache('group_rates',**save)
 print('COMPLETE')
if __name__=='__main__':main()

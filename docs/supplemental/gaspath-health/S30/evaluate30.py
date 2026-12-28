from replay30 import *
from thermal30 import extension
from itertools import chain
keys='first day end plateau both anyhit both_any reverse reverse_time after_max before first6 occupied'
def calmatch(x,y,z,w,rate):
 v=abs(z[x.l]);g=x.grp[x.l]
 _,a,b=np.unique(g,return_inverse=True,return_counts=True)
 s=np.argsort(v);k=v[s[np.searchsorted(np.cumsum(1/b[a[s]]/len(b)),1-rate-1.e-12)]]
 q=np.nextafter(k,-np.inf)
 lo=by(v>k,g).mean();hi=by(v>q,g).mean()
 assert lo<=rate+1.e-7 and hi>=rate-1.e-7
 f=(rate-lo)/max(1.e-12,hi-lo)
 def evaluate(c):return x.experiment(z,y,w,72,2.,c)[0]
 return (1-f)*evaluate(k)+f*evaluate(q)
def main():
 lock=guard('eval');d=data();x=Design(d);j=x.j;g=x.grp;step=d['step'][j]
 ref=pd.read_csv('reports/s21_codex/Bbackground.csv').query("budget=='one' and subset=='all'").set_index('method')
 old=pd.read_csv('reports/s21_codex/Bresponse.csv').query("budget=='one' and ramp_hours==72 and amplitude==2 and subset=='all'").set_index('method')
 results=[];trial=[];eq=[];extra=[];compare=[];endpoints={};replay={};budget={};rows=[];cases=[];base={}
 names=chain(methods(d,j),extension(d,j))
 for name,b,w in names:
  y0=x.raw(b,w);fast0=track(y0,g)
  for fast in [False,True]:
   y=fast0 if fast else y0;z=x.score(y);cut=x.cutoff(z);key=name+('_tracking' if fast else '')
   assert np.all(np.isfinite(y)) and cut>0
   if key=='fixed':same=cut
   q=x.l;gg=g[q];rate=by(abs(z[q])>cut,gg)
   qcal=x.c;events,per100=bgevents(z,cut,x.l,g)
   diff=np.abs(y-np.roll(y,1))
   pairs=np.column_stack([abs(y),abs(z)>cut,diff])
   for cohort,a in x.cohorts.items():
    u=by(pairs[a],g[a]);n=len(u)
    endpoints[key,cohort]=u
    results.append([key,cohort,n,a.sum(),cut,(abs(z[qcal])>cut).mean(),*u.mean(0),abs(y[a]).mean(),(abs(z[a])>cut).mean(),(u[:,1]>0).sum(),*ci(u[:,0]),*ci(u[:,1])])
   bgs=by(abs(z[q])>same,gg).mean()
   extra.append([key,events,per100,*np.quantile(rate,[0,.5,.9,1]),max(rate)/max(sum(rate),1.e-12),np.quantile(abs(y[q]),.99)])
   if (name.startswith('old_') or name in ('fixed','rolling')) and not fast:
    om=name.removeprefix('old_')
    u=ref.loc[om];assert np.allclose([cut,*endpoints[key,'late'].mean(0)[:2]],[u.threshold,u.mae,u.bg],atol=2.e-8)
   active=x.event&x.l
   cases.append([key,active.sum(),np.sum(abs(z[active])>cut),np.quantile(y[active],[.05])[0],np.median(y[active]),np.min(y[active])])
   if fast and name not in ('split','odd','fixed','dridge'):continue
   for h in (0,24,72,168):
    for amp in (2.,4.):
     u,s=x.experiment(z,y,w,h,amp,cut,fast);mu=u.mean(0)
     trial.append([key,h,int(amp),len(s),len(u),*mu,*ci(u[:,3]),*ci(u[:,4])])
     replay[key,h,int(amp)]=u
     if h==72 and amp==2 and not fast:
      if name.startswith('old_') or name in ('fixed','rolling'):
       v=old.loc[om]
       assert np.allclose(mu[[2,3,7]],[v.retained72,v.plateau,v.reverse],atol=3.e-8),(key,mu,v)
      ev=x.experiment(z,y,w,h,amp,same)[0]
      eq.append([key,'common',same,bgs,*ev.mean(0)[[3,4,7]]])
      for r in (.01,.05,.08):
       m=calmatch(x,y,z,w,r);budget[key,r]=m
       eq.append([key,'matched'+str(int(r*100)),0,r,*m.mean(0)[[3,4,7]]])
      if key in ['split','odd','dridge','fixed','old_bounded','old_strict','rolling','slope','external']:
       for c in np.unique(g[x.c]):
        q=np.quantile(abs(z[x.c&(g!=c)]),.99,method='higher')
        v=x.experiment(z,y,w,h,amp,q)[0].mean(0)
        base.setdefault(key,[]).append([q,by(abs(z[x.l])>q,g[x.l]).mean(),v[3],v[4],v[7]])
  print('evaluated',name,flush=True)
 for name,ctrl in [('split',u) for u in ['fixed','rolling','old_bounded','old_strict','external','tiny','static','noheat','free','random','nobridge','noadapt','oldbound','ridge','slope']]+[('odd',u) for u in ['split','fixed','old_bounded','old_strict','dridge','positive','oneway','smallnet','oddrandom','odd_only']]+[('odd_only','dridge_only'),('dridge','fixed'),('dridge_only','fixed')]:
  def row(q,sub,metric):
   compare.append([name,ctrl,sub,metric,len(q),sum(q<0),q.mean(),*ci(q)])
  for sub in x.cohorts:
   for c in ('','_tracking'):
    for idx,item in enumerate(['mae','background','increment']):
     row((endpoints[name+c,sub]-endpoints[ctrl+c,sub])[:,idx],sub,item+c)
  for idx,item in enumerate(keys.split()):
   row((replay[name,72,2]-replay[ctrl,72,2])[:,idx],'replay',item)
   if item in ('plateau','both','reverse'):
    for r in (.01,.05,.08):row((budget[name,r]-budget[ctrl,r])[:,idx],'matched'+str(int(r*100)),item)
 for name,v in base.items():
  for k,key in enumerate(['threshold','background','plateau','both','reverse']):
   rows.append([name,key,*np.quantile(np.array(v)[:,k],[0,.5,1])])
 write('performance',results,'method cohort groups points threshold calibration mae background increment pooled_mae pooled_bg triggered mae_low mae_high bg_low bg_high')
 write('responses',trial,'method hours amp trials groups '+keys+' plateau_low plateau_high both_low both_high')
 write('equal',eq,'method rule common_limit background plateau both reverse')
 write('episodes',extra,'method events per100h min median p90 max largest_share p99_abs')
 write('comparison',compare,'method control subset metric groups negative delta low high')
 write('case',cases,'method points triggered q05 median minimum')
 write('sensitivity',rows,'method metric lower median upper')
 print('COMPLETE evaluation')
if __name__=='__main__':main()

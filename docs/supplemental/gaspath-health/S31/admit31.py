from common31 import *
from fit31 import ci
from early31 import confirm
def scan(u):
 z=np.column_stack([(np.median(u[:,k:],1)-np.median(u[:,:k],1))*np.sqrt(k*(48-k))/24 for k in range(6,43)])
 a=np.argmax(abs(z),1)
 return abs(z[np.arange(len(u)),a]),a+6
def profile(t,h,ramp):
 if ramp:return np.clip((t-h*60+.5)/(ramp*60),0,1)
 return (t>=h*60).astype(float)
def form(d,x,s,delta):
 g=x['g'];p=x['period'];a=x['step'];q=x['q'];t=x['t'];G=np.flatnonzero(s['long'])
 r=x['y'];start=np.flatnonzero(a==0);ix=np.flatnonzero(d['step']==0)[:,None]+np.arange(48)
 assert len(G)==len(ix)==75
 daily=d['r'][ix];period=d['period'][ix[:,0]]
 assert np.array_equal(period,p[start[G]])
 full=np.full(len(start),-1);full[G]=np.arange(len(G))
 day_index=full[g];mask=(day_index>=0)&(a*65-65>=1499)
 assert np.sum((p==2)&mask)==7615
 cut=np.quantile(scan(daily)[0][period==0],.95,method='higher')
 assert abs(cut-1.220734961)<1.e-7
 ts=59+np.arange(48)[:,None]*30+np.arange(30)
 two=start[G,None]+np.arange(2);u=delta[two].mean(1)
 def run(h=0,slope=0,amp=0.):
  # All perturbations are independent trials restricted to the current segment.
  y=r+amp*profile(a[:,None]*65+np.arange(64),h,slope).mean(1)
  z=daily+amp*profile(ts,h,slope).mean(1)
  score,pos=scan(z);alert=score>cut
  early_raw=y[two].mean(1);early=early_raw-u
  old=z.mean(1);pre=np.array([v[:k].mean() for v,k in zip(z,pos)])
  early=y-delta-early[day_index];raw=y-early_raw[day_index];day=y-old[day_index]
  # Discard short-run rows before any use. Do not mix decisions or prior values across segments.
  switch=alert[day_index]
  out={'day':day,'early':early,'mean':.5*(early+day),'keep':np.where(switch,early,day),'raw':np.where(switch,raw,day),'prefix':np.where(switch,y-pre[day_index],day)}
  return out,alert,score,pos
 return run,mask,G,cut
def main():
 h=lock('admit');d=dict(np.load(S/'base.npz'));x=dict(np.load(R/'extend.npz'));s=dict(np.load(R/'short.npz'));delta=np.load(R/'earlyfit.npz')['delta']
 g=x['g'];p=x['period'];q=x['q'];t=int(x['t']);case=g[np.searchsorted(q,t)]
 run,mask,G,level=form(d,x,s,delta);unmod,flag,score,pos=run()
 cal=mask&(p==1);te=mask&(p==2)
 old=pd.read_csv(D/'early.csv').query("scope=='common' and cohort=='all'").set_index('method')
 fixed=np.quantile(abs(confirm(unmod['day'])[cal]),.99,method='higher')
 proper={};cuts={};details=[];rows=[];cases=[];changes=[];matched=[];loo=[];discreps=[]
 for key,y in unmod.items():
  z=confirm(y);cut=np.quantile(abs(z[cal]),.99,method='higher')
  cuts[key]=cut
  if key in ['day','early']:
   assert abs(old.loc[key,'cutoff']-cut)<1.e-8 and abs(old.loc[key,'mae']-by(abs(y[te]),g[te]).mean())<1.e-8
  for cohort,b in [('post',te),('excluding',te&(g!=case)),('cal',cal)]:
   gg=g[b];error=abs(y[b]);v=abs(z[b])
   xx=by(np.column_stack([error,v>cut,v>fixed]),gg)
   rows.append([key,cohort,len(xx),sum(b),cut,*xx.mean(0),np.mean(v>cut),sum(xx[:,1]>0)])
  ix=te&(g==case)
  cases.append([key,sum(ix),np.median(y[ix]),sum(z[ix]>cut),sum(z[ix]<-cut)])
  zz=abs(z[te]);_,ii,n=np.unique(g[te],return_inverse=True,return_counts=True)
  idx=np.argsort(zz);goal=by(abs(confirm(unmod['day'])[te])>fixed,g[te]).mean()
  th=zz[idx[np.searchsorted(np.cumsum(1/n[ii[idx]]/len(n)),1-goal)]]
  proper[key]=[('cal',cut),('common',fixed),('matched',th)]
 testmask=np.isin(G,g[te])
 assert np.sum(flag[testmask])==3
 for onset,ramp in [(0,0),(6,0),(12,0),(18,0),(26,0),(0,12),(6,12),(12,12)]:
  for A in (2.,4.):
   minus,fg0,_,_=run(onset,ramp,-A);plus,fg1,_,_=run(onset,ramp,A)
   hit=np.mean(np.stack([fg0,fg1])[:,testmask],0)
   changes.append([onset,ramp,A,sum(testmask),sum(flag[testmask]),sum(fg0[testmask]),sum(fg1[testmask]),np.mean((fg0&fg1)[testmask]),np.mean((fg0!=fg1)[testmask])])
   b=te&(x['step']*65-65>=(onset+ramp)*60);gg=g[b]
   track={}
   for key,y in unmod.items():
    loss=y[b];z=confirm(y)[b];dn=confirm(minus[key])[b];up=confirm(plus[key])[b]
    gain=np.stack([loss-minus[key][b],plus[key][b]-loss],1)/A
    for rule,cut in proper[key]:
     def calc(limit,ignore=False):
      quiet=abs(z)<=limit
      pred=np.column_stack([dn < -limit,up > limit])&quiet[:,None]
      return by(np.column_stack([~quiet,pred.mean(1),pred.all(1),gain.mean(1),(gain<-.00001).mean(1),(gain>1.00001).mean(1)]),gg)
     L=calc(cut);track[key,rule]=L
     details.append([key,onset,ramp,A,rule,len(L),len(z),cut,*L.mean(0)])
     if onset==12 and not ramp and A==2. and rule=='cal':
      ls=[]
      for skip in np.unique(g[cal]):
       th=np.quantile(abs(confirm(y)[cal&(g!=skip)]),.99,method='higher')
       ls.append([th,*calc(th).mean(0)[:3]])
      for j,metric in enumerate(['cut','background','added','both']):loo.append([key,metric,*np.quantile(np.array(ls)[:,j],[0,.5,1])])
   if onset==12 and ramp==0 and A==2.:
    for rule in ['cal','common','matched']:
     for key in ('keep','prefix','mean','raw','early'):
      for ctrl in ('day','keep'):
       if key==ctrl:continue
       v=track[key,rule]-track[ctrl,rule]
       for j,col in enumerate(('bg','added','both','net','negative','amplified')):
        w=v[:,j];discreps.append([key,ctrl,rule,col,len(w),sum(w>1.e-8),w.mean(),*ci(w)])
 write('admission_bg',rows,'method cohort runs windows cutoff mae background common_bg pooled_bg triggered')
 write('admission_shift',details,'method onset_h ramp_h amp rule runs windows cutoff background added both net negative amplified')
 write('admission_case',cases,'method windows median positive negative')
 write('admission_switch',changes,'onset_h ramp_h amp runs original negative positive both asymmetric')
 write('admission_diff',discreps,'method control rule metric runs higher delta low high')
 write('admission_loo',loo,'method metric lower median upper')
 print('COMPLETE',level)
if __name__=='__main__':main()

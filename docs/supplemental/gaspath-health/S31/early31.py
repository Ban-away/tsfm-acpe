from common31 import *
from fit31 import ci,weight,solve
from recoverfit31 import layout
def readout(s,x):
 # Restore the original fitted linear map from the original within-run normal equations only.
 i0,j0=s['a'],s['b'];use=s['period'][j0]==0;i=i0[use];j=j0[use]
 F=np.load(R/'rec_tangent.npz')['features']
 w=weight(s['group'][j]);mu=[];scale=[]
 for u in np.split(F,2,axis=1):
  a=u.astype(float);mu.append(np.average(a[i],axis=0,weights=w))
  scale.append(np.sqrt(w@np.sum((a[j]-a[i])**2,1))*np.sqrt(2.))
 def norm(a):return (a.astype(float)-np.concatenate(mu))/np.repeat(scale,1536)
 X=norm(F);A=(X[j]-X[i])*np.sqrt(w)[:,None]
 coef=A.T@solve(A@A.T+.01*np.eye(len(A)),(s['y'][j]-s['y'][i])*np.sqrt(w),assume_a='pos')
 orig=np.load(R/'recfit.npz')['paired_tangent'];err=np.max(abs(orig-X@coef))
 assert err<1.e-7,err
 out=np.full(len(x['g']),np.nan);sel=x['loc']>=0;out[sel]=orig[x['loc'][sel]]
 for worker in (0,1):
  z=np.load(R/f'extnet{worker}.npz');j=z['ix']
  assert np.isnan(out[j]).all() and len(np.unique(j))==len(j)
  for k in range(0,len(j),1024):
   sl=slice(k,k+1024);out[j[sl]]=norm(z['features'][sl])@coef
 assert np.isfinite(out).all()
 return orig,out,err
def confirm(y):
 prev=np.roll(y,1)
 return np.where(y*prev>0,np.sign(y)*np.minimum(abs(y),abs(prev)),0)
def main():
 h=lock('early');s=dict(np.load(R/'short.npz'));x=dict(np.load(R/'extend.npz'))
 orig,delta,err=readout(s,x)
 d=dict(np.load(S/'base.npz'));c=np.load('runs/sec_v5/base.npz')
 g=x['g'];q=x['q'];t=int(x['t']);age=x['step'];fold=x['period']
 start=np.flatnonzero(age==0);last=np.r_[start[1:],len(g)]
 assert len(start)==190 and np.array_equal(g[start],np.arange(len(start)))
 r=x['y'];correct=r-delta
 prev=s['y'][s['end']]-orig[s['end']]
 tail=prev[(g-1).clip(0)]
 a=start[g];b=np.minimum(a+1,last[g]-1)
 assert (g==g[b]).all()
 # The selected 48 half-hour endpoints cover 1440 actual consecutive minutes, starting after the initial quality history.
 oldq=c['q'][d['ids'][d['step']==0]]
 G=np.flatnonzero(s['long']);assert np.array_equal(q[start[G]]+25,oldq)
 first_day=np.zeros(len(start));first_day[G]=d['r'][np.flatnonzero(d['step']==0)[:,None]+np.arange(48)].mean(1)
 day_end=np.zeros(len(start),int);day_end[G]=oldq+47*30
 assert (day_end[G]-q[start[G]]+64==1499).all()
 onset=t-q[start]+63;cg=np.flatnonzero((onset>=0)&(t<=q[last-1]))
 assert len(cg)==1 and onset[cg[0]]==844
 terms={'carry':(correct-tail,'old'),'early_raw':(r-.5*(r[a]+r[b]),'two'),'first':(correct-correct[a],'first'),'second':(correct-correct[b],'second'),'early':(correct-.5*(correct[a]+correct[b]),'two'),'day':(r-first_day[g],'day')}
 assert np.max(abs(terms['carry'][0]-terms['early'][0]-(.5*(correct[a]+correct[b])-tail)))<1.e-7
 save('earlyfit',delta=delta)
 common=(s['long'][g])&(q-63-65>day_end[g])
 initial=age>=3
 masks={'common':common,'available':initial,'before_day':initial&(age*65+63<1499)&s['long'][g]}
 report=[];stats=[];case=[];test=[];proof=[];pairs=[]
 for scope,mask in masks.items():
  values={}
  for key,(y,source) in terms.items():
   if key=='day' and scope!='common':continue
   z=confirm(y)
   # Before-day evaluation uses the same calibration as all available for early estimation.
   cal=(initial if scope=='before_day' else mask)&(fold==1);te=mask&(fold==2)
   assert np.all(g[mask]==np.roll(g,1)[mask]) and np.all(age[mask]>=3)
   threshold=np.quantile(abs(z[cal]),.99,method='higher')
   assert threshold>0
   csel=te&(g==cg[0]);before=csel&(q<t);after=csel&(q-63>t)
   for label,take in [('all',te),('excluding',te&(g!=cg[0])),('cal',cal)]:
    A=by(np.column_stack([abs(y[take]),abs(z[take])>threshold,abs(z[take])>2]),g[take])
    stats.append([scope,key,label,len(A),sum(take),threshold,*A.mean(0),np.mean(abs(z[take])>threshold),sum(A[:,1]>0)])
   for side,pick in [('before',before),('after',after)]:
    if pick.any():
     hit=pick&(z< -threshold)
     case.append([scope,key,side,sum(pick),np.median(y[pick]),int(sum(hit)),int(q[hit].min()-t) if hit.any() else -1,int(q[pick].min()-t)])
   for onset_h in (0,6,12,26):
    time=onset_h*60
    # Change begins at the indicated minute in this segment, remains until its end.
    inc=np.clip((age*65+64-time)/64.,0,1)
    ref={'old':0.,'day':np.clip((1499-time)/1440.,0.,1.),'two':(inc[a]+inc[b])/2,'first':inc[a],'second':inc[b]}[source]
    gain=inc-ref
    sel=te&(age*65-65>=time)
    if not sel.any():continue
    for A in (2.,4.):
     up=confirm(y+A*gain);dn=confirm(y-A*gain)
     for rule,cut in [('cal',threshold),('one',1.),('two',2.)]:
      quiet=abs(z)<=cut;u=(up>cut)&quiet;v=(dn< -cut)&quiet
      G1=by(np.column_stack([gain[sel],~quiet[sel],.5*(u[sel]*1.+v[sel]),u[sel]&v[sel]]),g[sel])
      report.append([scope,key,onset_h,A,rule,len(G1),sum(sel),cut,*G1.mean(0)])
      values[key,onset_h,A,rule]=G1
   if scope=='common':
    # Direct minute-level addition for the day trial and corrected first two windows on the original timeline.
    kk=np.flatnonzero(te)
    for start_min in [0,360,720,1560]:
     shift=np.mean((age[kk,None]*65+np.arange(64))>=start_min,axis=1)
     direct=np.mean(np.arange(59,1499)>=start_min)
     assert np.allclose(direct,np.clip((1499-start_min)/1440,0,1))
     assert np.max(abs(shift-np.clip((age[kk]*65+64-start_min)/64.,0,1)))<1.e-12
  if scope=='common':
   for ctrl in ['day','early_raw','second','carry']:
    for rule in ['cal','one','two']:
     for A in (2.,4.):
      for t0 in (0,6,12,26):
       v=values['early',t0,A,rule]-values[ctrl,t0,A,rule]
       for j,col in enumerate(('retention','background','new','both')):
        z=v[:,j];pairs.append([ctrl,rule,A,t0,col,len(v),sum(z>0),z.mean(),*ci(z)])
 write('early',stats,'scope method cohort runs windows cutoff mae background fixed2_bg pooled_bg triggered')
 write('early_shift',report,'scope method onset_h amp rule runs windows cutoff retention background added both')
 write('early_case',case,'scope method side windows median below first_negative_min first_available_min')
 write('early_pair',pairs,'control rule amp onset_h metric runs higher delta low high')
 write('reuse',[[len(g),sum(x['loc']>=0),sum(x['loc']<0),err,len(start),int(onset[cg[0]]),sum(common&(fold==2))]],'windows reused new_windows reconstruction runs event_minutes common_post')
 print('COMPLETE early')
if __name__=='__main__':main()

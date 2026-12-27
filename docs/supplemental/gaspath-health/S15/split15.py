"""Additional analysis after shared-threshold replay, fixed budget by branch."""
from score15 import *
def direct(kind):
 v=[]
 for seed in [42,123,789]:
  with np.load(f'runs/s9_codex/three/all_direct_{kind}_{seed}.npz') as z:
   assert np.array_equal(ev,z['idx'])
   p=z['pred'].astype(float);v.append(p[:,:1]+p[:,3:])
 a=errors('uncorrected');a[ev]-=np.mean(v,0)
 return a
def budget(a,frac):
 z=np.sort(a[jc])[::-1]
 for k in range(len(jc)//200,-1,-1):
  cut=z[k]
  if events(jc[a[jc]>cut])*1200<=len(jc)*frac:return cut
 raise ValueError()
def report14(b):
 d=center(b-np.roll(b,288,0));z=d[cal&(age>=299)]
 mu=np.median(z,0);sig=1.4826*np.median(abs(z-mu),0)
 score=abs(triple((d-mu)/sig));rows=[]
 old=pd.read_csv('reports/s14_codex/continuous.csv').query("model=='pre' & hours==24").iloc[0]
 for name,mask,expected in [('cal',cal,old.cal_events),('late',te,old.events)]:
  j=I[mask&(age>=301)];f=score[j]>old.threshold
  assert events(j[f.any(1)])==expected
  rows.append([name,len(j)/12,expected,f.any(1).mean(),f[:,0].mean(),f[:,1:].any(1).mean(),*(f.mean(0)[1:])])
 save15('historical',rows,'period hours events occupancy common local '+' '.join(['branch'+str(i) for i in range(1,9)]))
def split():
 guard=(R/'split.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
 rates={};background=[];rows=[];comp=[];tails=[]
 for kind in ['pre','shortOnly','raw','rand1','rand2','rand3']:
  a=direct(kind);b,h,e=residuals(a)
  if kind=='pre':
   assert np.array_equal(a,errors('direct9'))
   report14(b)
  for mode in ['lag24','lag48','initial','ema','bounded']:
   v=b-ref(mode,b,h,e,I);d=center(v)
   zz=d[jc];mu=np.median(zz,0);sig=1.4826*np.median(abs(zz-mu),0)
   f=abs(triple((d-mu)/sig))
   cut=np.array([budget(f[:,0],1.5)]+[budget(f[:,1:].max(1),1.5)]*8)
   hit=f>cut;alarm=hit.any(1)
   assert alarm[jc].mean()<=.01 and events(jc[alarm[jc]])*1200<=3*len(jc)
   for label,j in [('cal',jc),('late',jt)]:
    cnt=events(j[alarm[j]]);cm=hit[j,0];loc=hit[j,1:].any(1)
    background.append([kind,mode,label,cnt,cnt*1200/len(j),alarm[j].mean(),cm.mean(),loc.mean(),cut[0]*sig[0],np.median(cut[1:]*sig[1:]),by(alarm[j],s[j]).mean()])
    if kind=='pre':
     shared=calibrate(f.max(1));tails.append([mode,label,*(f[j]>shared).mean(0),*hit[j].mean(0)])
   for prior in profiles[:3]:
    for amp in [2,4]:
     z=(center(v[ix][:,None]+injected(mode,prior,amp,e))-mu)/sig
     out=(z>cut).all(2).astype(int)-(z< -cut).all(2).astype(int)
     correct=(out[:,np.arange(18),ch]==sign)&((out!=0).sum(2)==1)&~alarm[ids,None]
     rate=avg@correct
     for label,sl in [('common',slice(0,2)),('single',slice(2,18))]:
      rr=rate[:,sl].mean(1)
      rates[kind,mode,prior,amp,label]=rr
      rows.append([kind,mode,prior,amp,label,rr.mean(),correct[:,sl].mean(),np.median(rr),np.sum(rr>0),alarm[ids].sum()])
  print('split',kind)
 for (kind,mode,prior,amp,label),rr in rates.items():
  if kind!='pre':continue
  pairs=[(u,mode) for u in ['shortOnly','raw','rand1','rand2','rand3']]
  if mode=='lag48':pairs+=[('pre','lag24'),('pre','initial')]
  if mode=='bounded':pairs+=[('pre','ema')]
  for k,m in pairs:
   delta=rr-rates[k,m,prior,amp,label]
   comp.append([mode,k,m,prior,amp,label,delta.mean(),*ci(delta),np.sum(delta>1e-10),np.sum(delta< -1e-10)])
 save15('separate_background',background,'model mode period events per100 occupancy common local common_limit median_local_limit run_occupancy')
 save15('separate_detection',rows,'model mode prior amplitude target rate pooled median_run runs_any background')
 save15('separate_paired',comp,'pre_mode control control_mode prior amplitude target diff lo hi wins losses')
 save15('tails',tails,'mode period '+' '.join(f'{k}_{j}' for k in ['shared','split'] for j in range(9)))
 print('COMPLETE')
if __name__=='__main__':split()

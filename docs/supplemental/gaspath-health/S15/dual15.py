"""Two-lag union, recalibrated for branch multiplicity on calibration only."""
from split15 import *
def dual():
 guard=(R/'dual.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
 rates={};background=[];rows=[];comp=[]
 sep=pd.read_csv(D/'separate_detection.csv')
 for k in ['pre','shortOnly','raw','rand1','rand2','rand3']:
  a=direct(k);b,_,e=residuals(a);scale=[];stream=[];j0=[]
  for lag in [288,576]:
   v=b-np.roll(b,lag,0);d=center(v)
   zz=d[jc];mu=np.median(zz,0);sig=1.4826*np.median(abs(zz-mu),0)
   f=triple((d-mu)/sig)
   cut=np.array([budget(abs(f[:,0]),1.5)]+[budget(abs(f[:,1:]).max(1),1.5)]*8)
   scale.append([mu,sig*cut]);stream.append(f/cut);j0.append(v[ix])
  stream=np.stack(stream,1)
  for label,modes in [('lag24',[0]),('lag48',[1]),('dual',[0,1])]:
   raw=abs(stream[:,modes]).max(1)
   level=np.array([budget(raw[:,0],1.5)]+[budget(raw[:,1:].max(1),1.5)]*8)
   if len(modes)==1: assert np.allclose(level,1)
   alarm=(raw>level).any(1)
   assert alarm[jc].mean()<=.01 and events(jc[alarm[jc]])*1200<=3*len(jc)
   for part,j in [('cal',jc),('late',jt)]:
    cnt=events(j[alarm[j]])
    background.append([k,label,part,cnt,1200*cnt/len(j),alarm[j].mean(),by(alarm[j],s[j]).mean(),level[0],level[1]])
   for prior in profiles[:3]:
    for amp in [2,4]:
     signs=[]
     for r in modes:
      delta=injected(['lag24','lag48'][r],prior,amp,e)
      mu,w=scale[r];z=(center(j0[r][:,None]+delta)-mu)/(w*level)
      signs.append(np.stack([(z>1).all(2),(z< -1).all(2)],-1))
     flag=np.logical_or.reduce(signs)
     correct=flag[:,np.arange(18),ch,(sign<0).astype(int)]&(flag.sum((2,3))==1)&~alarm[ids,None]
     rate=avg@correct
     for target,sl in [('common',slice(0,2)),('single',slice(2,18))]:
      rr=rate[:,sl].mean(1)
      rates[k,label,prior,amp,target]=rr
      if label!='dual':
       old=sep[(sep.model==k)&(sep['mode']==label)&(sep.prior==float(prior))&(sep.amplitude==amp)&(sep.target==target)]
       assert abs(old.rate.item()-rr.mean())<1.e-7
      rows.append([k,label,prior,amp,target,rr.mean(),correct[:,sl].mean(),np.median(rr),np.sum(rr>0),alarm[ids].sum()])
  print('joint',k)
 for (k,mode,prior,amp,label),rr in rates.items():
  if k!='pre' or mode!='dual':continue
  for u,m in [('pre','lag24'),('pre','lag48')]+[(u,'dual') for u in ['shortOnly','raw','rand1','rand2','rand3']]:
   diff=rr-rates[u,m,prior,amp,label]
   comp.append([u,m,prior,amp,label,diff.mean(),*ci(diff),np.sum(diff>1e-10),np.sum(diff< -1e-10)])
 save15('dual_background',background,'model mode period events per100 occupancy run_occupancy common_factor local_factor')
 save15('dual_detection',rows,'model mode prior amplitude target rate pooled median_run runs_any background')
 save15('dual_paired',comp,'control control_mode prior amplitude target diff lo hi wins losses')
 print('COMPLETE')
if __name__=='__main__':dual()

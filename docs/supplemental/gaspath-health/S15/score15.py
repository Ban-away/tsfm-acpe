from base15 import *
guard=(R/'score.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
ix=ids[:,None]+np.arange(-2,1)
group=s[ids]
gs=np.unique(group)
avg=np.stack([(group==j)/np.sum(group==j) for j in gs])
def response(prior):
 t=np.arange(-589,1)
 if prior=='existing':return np.ones(len(t))
 a=float(prior)
 return a*np.clip((t+576)/275,0,1)+(1-a)*np.clip((t+288)/288,0,1)
def effect(mode,prior,e):
 # Exact linear response to 1 degree before bounding. Shift present from
 # segment start changes the initial reference but not the centered EMA.
 u=response(prior);v=smooth(u)
 if prior=='existing' and mode!='population':return np.zeros(3)
 if mode=='population' or mode=='initial':return v[-3:]
 if mode.startswith('lag'):
  lag=int(mode[3:])*12
  return v[-3:]-v[-lag-3:-lag]
 if mode=='ema':return v[-3:]-ema_before(u)[-3:]
 return v[-3:]
profiles=['0','0.5','1','existing']
sign=np.array([1,-1]*9)
ch=np.arange(9).repeat(2)
vec=np.vstack([np.ones(8),np.eye(8)])[ch]*sign[:,None]
def injected(mode,prior,amp,e):
 u=vec[:,None,:]*amp
 raw=effect(mode,prior,e)[None,:,None]*u
 if mode=='bounded' and prior!='existing':
  a=e[ix][:,None,:,:]
  delta=ema_before(response(prior))[-3:][None,:,None]*u
  raw=raw-(np.clip(a+delta,-.5,.5)-np.clip(a,-.5,.5))
 return raw
def run():
 rows=[];stats=[];profiles_out=[];paired={}; branch=[]
 for k in allk+['direct9','uncorrected']:
  a=errors(k);b,h,e=residuals(a)
  for mode in modes:
   if k=='direct9' and mode=='population':continue
   v=b-ref(mode,b,h,e,I)
   d=center(v)
   zz=d[jc];mu=np.median(zz,0);sig=1.4826*np.median(abs(zz-mu),0);assert (sig>0).all()
   confirm=triple((d-mu)/sig)
   level=abs(confirm).max(1);cut=calibrate(level)
   alarm=level>cut
   for lab,j in [('cal',jc),('late',jt)]:
    cnt=events(j[alarm[j]])
    stats.append([k,mode,lab,len(j)/12,len(set(s[j])),cnt,1200*cnt/len(j),alarm[j].mean(),by(alarm[j],s[j]).mean(),(abs(confirm[j,0])>cut).mean(),(abs(confirm[j,1:]).max(1)>cut).mean(),cut,sig[0]*cut,np.median(sig[1:])*cut])
   bg=alarm[ids]
   for prior in profiles:
    for amp in [2,4]:
     change=injected(mode,prior,amp,e)
     z=(center(v[ix][:,None]+change)-mu)/sig
     out=(z>cut).all(2).astype(int)-(z< -cut).all(2).astype(int)
     correct=(out[:,np.arange(18),ch]==sign)&((out!=0).sum(2)==1)&~bg[:,None]
     if prior=='existing' and mode!='population':assert not correct.any()
     rate=avg@correct
     for label,sl in [('common',slice(0,2)),('single',slice(2,18))]:
      rr=rate[:,sl].mean(1)
      paired[k,mode,prior,amp,label]=rr
      rows.append([k,mode,prior,amp,label,len(ids),len(gs),bg.sum(),rr.mean(),correct[:,sl].mean(),np.median(rr),np.sum(rr>0)])
     if k in ['direct9','physical','pre']:
      for j in range(9):profiles_out.append([k,mode,prior,amp,j,rate[:,2*j].mean(),rate[:,2*j+1].mean()])
  print('evaluated',k)
 save15('monitor',stats,'model mode period hours runs events per100 occupancy run_occupancy common_occupancy local_occupancy cut common_limit median_local_limit')
 save15('detection',rows,'model mode prior amplitude target trials runs background rate pooled median_run runs_any')
 save15('channels',profiles_out,'model mode prior amplitude target positive negative')
 for k,m,l,r in [('direct9','lag48','direct9','lag24'),('direct9','bounded','direct9','ema'),('direct9','lag48','physical','lag48'),('direct9','lag48','uncorrected','lag48'),('pre','lag48','physical','lag48'),('direct9','initial','direct9','lag48'),('direct9','lag48','direct9','bounded')]:
  for prior in profiles[:3]:
   for amp in [2,4]:
    for label in ['common','single']:
     a=paired[k,m,prior,amp,label]-paired[l,r,prior,amp,label]
     branch.append([k,m,l,r,prior,amp,label,a.mean(),*ci(a),np.sum(a>1e-10),np.sum(a< -1e-10)])
 save15('paired',branch,'first mode second control prior amplitude target diff lo hi wins losses')
 print('COMPLETE')
if __name__=='__main__':run()

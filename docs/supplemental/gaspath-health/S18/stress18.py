from evaluate18 import *
from timecourse16 import calculate
def locals17():
 grad,noise=gradient();slow=calibration(grad,.0025,.75)
 with np.load(S17/'profile_transitionfine.npz') as file:
  z=np.zeros((n,2,8));z[file['idx']]=file['base']
  fp=calibration(z[:,0]/np.sqrt(z[:,1]+np.median(z[jc,1],0)),.0025,.75)
 b=hourly('none');local=slow[2].copy()
 for j in [parts['short'],parts['early']]:
  v=calculate(b[j[:,None,None]+np.arange(-2,1)[:,None]-np.arange(24,-1,-1)*12])
  val=v[...,0,:]/np.hypot(v[...,1,:],noise)
  local[j]=((val>slow[0]+slow[1]).all(1)|(val<slow[0]-slow[1]).all(1)).any(1)
 return local|fp[2]
def cal(v,l):
 mu=np.median(v[l]);a=abs(triple((v-mu)[:,None])[:,0]);r=a[l]
 top=np.sort(r)[::-1]
 for k in range(len(l)//200,-1,-1):
  cut=top[k]
  if events(l[r>cut])*1200<=len(l)*1.5:break
 return mu,cut,a
def run():
 lock=guard('stress')
 X,e=allpairs('pre')
 local=locals17();j=parts['all']
 inc=inject('new',24);fraction=inc[:,-1]-inc[:,0]
 sign=np.array([-1.,1.]);off=fraction[None,:,None]*sign[None,None,:]*2
 rows=[];sens=[];loo=[];replay=[];combined=[];deltas={};paired=[]
 for m in ['base','speed','pressure','mech','linear','free','combined','boundary']:
  fun=predictor('pre',m);v=e-fun(X)
  mu,w,strength=cal(v,jc);base_w=cal(e,jc)[1]
  assert np.array_equal(strength[j]>w,calibration(v[:,None],.005,1.5)[2][j])
  injected={}
  for k in [0,1,-1]:
   u=np.broadcast_to(X[ix][:,:,None,:],(len(ids),3,2,12)).copy()
   for c,r in [(6,3),(7,1.5),(10,3),(11,1.5)]:u[:,:,:,c]+=off*k*r
   injected[k]=e[ix][:,:,None]+off-fun(u)
  for label,cut in [('calibrated',w),('fixed',base_w)]:
   bg=strength>cut;joint=bg|local
   def detect(a,bg0):return (((a-mu)*sign>cut).all(1)&~bg0[ids,None])
   a=[rate(detect(t,bg)) for t in injected.values()]
   rows.append([m,label,cut,bg[jc].mean(),eventrate(bg,jc),bg[j].mean(),eventrate(bg,j),*a,joint[j].mean(),eventrate(joint,j),rate(detect(injected[0],joint))])
   deltas[m,label]=clean_group(detect(injected[0],bg))
  for drop in np.unique(s[jc]):
   l=jc[s[jc]!=drop];a,b,c=cal(v,l)
   ok=((injected[0]-a)*sign>b).all(1)&~(c[ids,None]>b)
   loo.append((m,b,(c[j]>b).mean(),rate(ok)))
  # Strict first correct 24h common change, earlier local alerts disqualify quiet trials.
  idx=ids[:,None]+np.arange(-289,1)
  t=np.arange(-289,1)[:,None]+np.arange(-11,1)
  ramp=np.maximum(0,1+t/288).mean(1)
  # Recompute local trend on pre-minimum points, fast branch already has valid history.
  if m=='base':
   a=hourly('none');grad,noise=gradient();slow=calibration(grad,.0025,.75)
   z0=np.concatenate([calculate(a[r[:,:,None]-np.arange(24,-1,-1)*12]) for r in np.array_split(idx,10)])
   slow0=abs(triple((z0[...,0,:]/np.hypot(z0[...,1,:],noise)-slow[0])/slow[1]))[:,:, :].max(2)>1
   with np.load(S17/'profile_transitionfine.npz') as f:
    z=np.zeros((n,2,8));z[f['idx']]=f['base']
    fast=calibration(z[:,0]/np.sqrt(z[:,1]+np.median(z[jc,1],0)),.0025,.75)[2]
   loc=slow0[:,2:]|fast[idx[:,2:]]
   assert np.array_equal(loc[:,-1],local[ids])
  quiet=~((strength[idx[:,2:]]>w)|loc).any(1)[:,None]
  for amp in [2,4]:
   for k in [0,1,-1]:
    u=np.broadcast_to(X[idx][:,None,:,:],(len(ids),2,290,12)).copy()
    move=sign[None,:,None]*amp*ramp
    for c,r in [(6,3),(7,1.5),(10,3),(11,1.5)]:u[...,c]+=move*k*r
    d=(e[idx][:,None]+move-fun(u)-mu)*sign[None,:,None]
    conf=triple(d[...,None])[:,:,2:,0]
    trigger=abs(conf)>w;first=trigger.argmax(2)
    good=(np.take_along_axis(conf,first[:,:,None],axis=-1)[:,:,0]>w)&quiet
    replay.append([m,amp,k,quiet.sum(),rate(quiet),rate(good),rate(quiet&~good&trigger.any(2)),rate(good&(first<216)),rate(quiet&(conf[:,:,-1]>w))])
  print('evaluated',m)
 for m in set(a[0] for a in loo):
  a=np.array([v[1:] for v in loo if v[0]==m]);b=np.array([v[1:] for v in loo if v[0]=='base'])
  for i,key in enumerate(['width','occupancy','temp2']):
   dif=a[:,i]-b[:,i]
   sens.append([m,key,a[:,i].min(),np.median(a[:,i]),a[:,i].max(),np.sum(dif>1e-8),np.sum(dif< -1e-8)])
  for rule in ['calibrated','fixed']:
   v=deltas[m,rule]-deltas['base',rule]
   paired.append([m,rule,v.mean(),*ci(v),(v>1e-9).sum(),(v< -1e-9).sum()])
 save('sensitivity',rows,'method calibration cut cal_occ cal_per100 common_occ common_per100 temp2 same2 opposite2 joint_occ joint_per100 joint_temp2')
 save('recalibration',sorted(sens),'method metric low median high above_base below_base')
 save('fixed_pairs',sorted(paired),'method calibration diff lo hi positive negative')
 save('first',replay,'method amplitude direction quiet_trials quiet_rate first_correct first_wrong first18 terminal_quiet')
 print('COMPLETE')
if __name__=='__main__':run()

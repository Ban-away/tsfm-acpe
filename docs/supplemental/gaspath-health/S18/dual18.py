from stress18 import locals17
from history18 import avg0
from base18 import *
def processed(k,gap,T):
 if k=='direct':a=T
 else:a=T-estimates(k)[:,:1]
 return component(a-np.roll(a,gap,0))[:,0]
def norm0(v,gap):
 j=I[cal&(age>=gap+13)]
 mu,w,alarm=calibration(v[:,None],.005,1.5,j)
 return (v-mu)/w,alarm,mu.item(),w.item()
def combined():
 lock=guard('dual')
 with np.load(R/'focused_seconds.npz') as data:anchor=int(data['anchor'])
 i=np.searchsorted(q,anchor);dt=q-anchor
 T=hourly('none');local=locals17()
 j3=I[cal&(age>=49)];t3=I[te&(age>=49)];short=t3[age[t3]<301]
 late=parts['all'];observed=t3[(s[t3]==s[i])&(dt[t3]>=0)&(dt[t3]<60)]
 q0=ids-144
 rows=[];stats=[];comp=[];rr={};old=pd.read_csv(D/'history_replay.csv')
 for k in ['direct','pre','shortOnly','rand1','rand2','rand3']:
  a=processed(k,36,T);b=processed(k,288,T)
  x3,b3,m3,w3=norm0(a,36);x24,b24,m24,w24=norm0(b,288)
  c3=triple(x3[:,None])[:,0];c24=triple(x24[:,None])[:,0]
  valid24=age>=301
  r=np.maximum(abs(c3),np.where(valid24,abs(c24),0));val=r[j3]
  top=np.sort(val)[::-1]
  for count in range(len(j3)//200,-1,-1):
   cut=top[count]
   if events(j3[val>cut])*1200<=len(j3)*1.5:break
  alt=np.where(valid24,abs(c24),abs(c3))
  top=np.sort(alt[j3])[::-1]
  for count in range(len(j3)//200,-1,-1):
   altcut=top[count]
   if events(j3[alt[j3]>altcut])*1200<=len(j3)*1.5:break
  for rule in ['3h','switch','switch_cal','dual']:
   threshold=cut if rule=='dual' else (altcut if rule=='switch_cal' else 1.)
   if rule=='3h':alarm=b3.copy()
   elif rule=='switch':alarm=np.where(valid24,b24,b3)
   elif rule=='switch_cal':alarm=alt>altcut
   else:alarm=r>cut
   if rule!='switch':assert alarm[j3].mean()<=.005 and eventrate(alarm,j3)<=1.5
   loc=local.copy();loc[~valid24]=False
   full=alarm|loc
   fo=observed[alarm[observed]]
   stats.append([k,rule,w3,w24,threshold,alarm[j3].mean(),eventrate(alarm,j3),alarm[t3].mean(),eventrate(alarm,t3),alarm[short].mean(),eventrate(alarm,short),alarm[late].mean(),eventrate(alarm,late),full[t3].mean(),eventrate(full,t3),dt[fo[0]] if len(fo) else -1])
   for name in ['step','linear30','linear24h']:
    j=q0[:,None]+np.arange(-2,12) if name!='linear24h' else ids[:,None]+np.arange(-2,1)
    u=np.arange(-2,12) if name!='linear24h' else np.arange(-2,1)+288
    assert (age[j[:,2]]>=301).all()
    def f0(offset):
     v=offset[:,None]-np.arange(12)
     if name=='step':return (v>=0).mean(1)
     return np.clip((v+.5)/6,0,1).mean(1) if name=='linear30' else np.clip(v/288,0,1).mean(1)
    for amp in [2,4]:
     def conf(v,lag,width):
      shift=(f0(u)-f0(u-lag))/width*amp
      score=v[j][:,None,:]*np.array([1.,-1])[None,:,None]+shift
      return triple(score[...,None])[:,:,2:,0]
     aa=conf(x3,36,w3);bb=conf(x24,288,w24)
     if rule=='3h':bb=np.zeros_like(aa)
     if rule.startswith('switch'):aa=np.zeros_like(bb)
     pos=(aa>threshold)|(bb>threshold);neg=(aa< -threshold)|(bb< -threshold)
     first=(pos|neg).argmax(-1)
     ok=np.take_along_axis(pos&~neg,first[...,None],-1)[...,0]
     good=ok&~alarm[j[:,2:]].any(-1)[:,None]
     y0=clean_group(good)
     rr[k,rule,name,amp]=y0
     if k in ['direct','pre'] and rule in ['3h','switch']:
      h=180 if rule=='3h' else 1440
      ref=old[(old.method==k)&(old.lag_minutes==h)&(old.path==name)&(old.amp==amp)]
      assert abs(y0.mean()-ref.first_correct.item())<1.e-7
     rows.append([k,rule,name,amp,y0.mean(),rate(ok&~full[j[:,2:]].any(-1)[:,None])])
  print(k)
 for (k,rule,name,amp),v in rr.items():
  if k!='pre':continue
  for control in ['direct','shortOnly','rand1','rand2','rand3']:
   d=v-rr[control,rule,name,amp]
   comp.append([rule,name,amp,control,d.mean(),*ci(d),sum(d>1e-8),sum(d< -1e-8)])
 save('dual',rows,'encoder rule trajectory amplitude common joint')
 save('dual_bg',stats,'encoder rule limit3 limit24 factor cal_occ cal_per100 occ per100 early_occ early_per100 late_occ late_per100 joint_occ joint_per100 first_focus')
 save('dual_pairs',comp,'rule trajectory amplitude control diff lo hi positive negative')
 print('COMPLETE')
if __name__=='__main__':combined()

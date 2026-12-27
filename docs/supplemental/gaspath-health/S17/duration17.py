"""Additional sensitivity. Gap measured between final samples of the two three-point means."""
from step17 import *
def offsets(lag):return np.array([-lag-2,-lag-1,-lag,0,0,-2,-1,0])
def evaluate(x,lag,floor=None):
 v,r=differences(x,'stable')
 if floor is None:floor=np.median(r[jc],0)
 return v/np.sqrt(r+floor),floor
def build(lag):
 a,floor=evaluate(temperatures[I[:,None]+offsets(lag)],lag)
 mu=np.median(a[jc],0);scale=1.4826*np.median(abs(a[jc]-mu),0)
 return triple((a-mu)/scale),mu,scale,floor
def threshold(v):
 z=v[jc];top=np.sort(z)[::-1]
 for k in range(len(jc)//400,-1,-1):
  cut=top[k]
  if events(jc[z>cut])*1200<=len(jc)*.75:return cut
 raise ValueError()
def curves():
 t=np.arange(-18,12)
 return {'exact':(t>=0).astype(float),'partial':np.clip(t+.5,0,1),'linear15':np.clip((t+.5)/3,0,1),'linear30':np.clip((t+.5)/6,0,1),'thermal5':1-np.exp(-np.maximum(t+.5,0)),'thermal15':1-np.exp(-np.maximum(t+.5,0)/3),'pulse':(t==0).astype(float)}
def run():
 lock=guard('duration')
 slow,noise,fast=setup();d=change('pre','robust');cp=criterion(d)
 vp=ids[:,None]-144+np.arange(-2,12)
 store={lag:build(lag) for lag in [5,8,11]}
 specs={'lag5':[5],'lag8':[8],'lag11':[11],'multi':[5,8,11]}
 cuts={};backs=[];rows=[];tests=[]
 for name,lags in specs.items():
  bg=np.maximum.reduce([abs(store[lag][0]).max(-1) for lag in lags])
  cut=threshold(bg);alarm=bg>cut
  cuts[name]=(cut,alarm)
  if name=='lag5':assert np.array_equal(alarm[valid],fast['stable'][0][2][valid])
  joint=cp[2]|slow['half'][2]|alarm
  backs.append([name,*splitmetrics(joint),alarm[jt].mean(),eventrate(alarm,jt)])
 old=pd.read_csv(D/'jumps.csv')
 for label,curve in curves().items():
  for amp in [2,4]:
   vecs=vec[2:]
   z0,z1,dc=step_data(vp,curve[-25:],vecs,amp)
   def trend(z):return flags(z[...,0,:]/np.hypot(z[...,1,:],noise),slow['half'])
   bg=cp[2][vp[:,2:]]|(trend(z0)!=0).any(-1)
   c=flags(component(d[vp][:,None]+dc),cp)[...,0]
   f=trend(z1);zs={}
   for lag,(v,mu,scale,floor) in store.items():
    off=offsets(lag);base=temperatures[vp[...,None]+off]
    inc=curve[np.arange(-2,12)[:,None]+off+18]
    val,_=evaluate(base[:,None]+amp*inc[:,:,None]*vecs[:,None,None,:],lag,floor)
    zs[lag]=triple((val-mu)/scale)[:,:,2:]
   for name,lags in specs.items():
    cut,alarm=cuts[name]
    quiet=~(bg|alarm[vp[:,2:]]).any(1)[:,None]
    pos=(f>0)|np.logical_or.reduce([zs[lag]>cut for lag in lags])
    neg=(f<0)|np.logical_or.reduce([zs[lag]<-cut for lag in lags])
    active=pos.sum(-1)+neg.sum(-1)+(c!=0)
    match=np.take_along_axis(np.where(sign[None,2:,None,None]>0,pos,neg),(ch[2:]-1)[None,:,None,None],axis=-1)[...,0]&(active==1)
    first=(active>0).argmax(-1)
    correct=np.take_along_axis(match,first[...,None],axis=-1)[...,0]
    good=quiet&correct;bad=quiet&~correct&(active>0).any(-1)
    if name=='lag5' and label in ['exact','pulse']:
     prev=old[(old.common=='robust')&(old.step=='stable')&(old.pattern==('step' if label=='exact' else label))&(old.target=='single')&(old.amplitude==amp)]
     assert abs(rate(good)-prev.first_clean.item())<1.e-7
    rows.append([name,label,amp,quiet.sum(),rate(quiet),rate(good),rate(bad),rate(good&(first<=6)),rate(quiet&(active>0).any(-1))])
    if name in ['lag5','multi']:
     for j in range(8):tests.append([name,label,amp,j+1,*((avg@good[:,j*2:j*2+2]).mean(0))])
  print('evaluated',label)
 save('duration',rows,'method trajectory amplitude quiet_trials quiet_rate first_clean wrong_first first30 any_trigger')
 save('duration_probes',tests,'method trajectory amplitude probe positive negative')
 save('duration_bg',backs,'method cal_per100 cal_occ joint_per100 joint_occ joint_run_occ step_occ step_per100')
 print('COMPLETE')
if __name__=='__main__':run()

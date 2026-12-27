from step17 import *
from phase17 import labels,curve17
def pool(z,mode):
 if mode=='fixed':return z[...,0,:],-z[...,0,:]
 if mode=='any':return z.max(-2),-z.min(-2)
 v=np.sort(z,axis=-2)
 return v[...,-2,:],-v[...,1,:]
def levels(z,mode):return np.maximum(*pool(z,mode)).max(-1)
def threshold(z,j):
 r=z[j];top=np.sort(r)[::-1]
 for k in range(len(j)//400,-1,-1):
  cut=top[k]
  if events(j[r>cut])*1200<=len(j)*.75:return cut
 raise ValueError()
def evaluate():
 lock=guard('phase_eval');slow,noise,fast=setup()
 d=change('pre','robust');cp=criterion(d)
 vp=ids[:,None]-144+np.arange(-2,12)
 cache={};rows=[];backs=[];check=0;paired=[]
 modes=['fixed','any','two']
 previous=pd.read_csv(D/'duration.csv')
 for label in labels:
  for amp in [2,4]:
   profile=curve17(np.arange(-13,12)*5,label)
   z0,z1,dc=step_data(vp,profile,vec[2:],amp)
   def trend(z):return flags(z[...,0,:]/np.hypot(z[...,1,:],noise),slow['half'])
   bg=cp[2][vp[:,2:]]|(trend(z0)!=0).any(-1)
   c=flags(component(d[vp][:,None]+dc),cp)[...,0]
   f=trend(z1)
   cache[label,amp]=bg,c,f
 for lag in [5,6]:
  with np.load(R/f'phase{lag}.npz') as ff:
   base=ff['original'];cl=ff['bg'];late=ff['late']
   params={};rr={}
   for m in modes:
    sc=np.zeros(n);sc[jc]=levels(cl,m);sc[jt]=levels(late,m)
    cut=threshold(sc,jc);alarm=sc>cut
    if lag==5 and m=='fixed':assert np.array_equal(alarm[valid&(te|cal)],fast['stable'][0][2][valid&(te|cal)])
    joint=cp[2]|slow['half'][2]|alarm
    params[m]=cut,levels(base,m)>cut
    backs.append([lag,m,*splitmetrics(joint),alarm[jt].mean(),eventrate(alarm,jt),cut])
   for label in labels:
    for amp in [2,4]:
     bg,c,f=cache[label,amp];v=ff[label+str(amp)]
     for m,(cut,original) in params.items():
      quiet=~(bg|original).any(1)[:,None]
      p,r=pool(v,m);pos=(f>0)|(p>cut);neg=(f<0)|(r>cut)
      active=pos.sum(-1)+neg.sum(-1)+(c!=0)
      match=np.take_along_axis(np.where(sign[None,2:,None,None]>0,pos,neg),(ch[2:]-1)[None,:,None,None],axis=-1)[...,0]&(active==1)
      first=(active>0).argmax(-1)
      good=quiet&np.take_along_axis(match,first[...,None],axis=-1)[...,0]
      bad=quiet&~good&(active>0).any(-1)
      rr[label,amp,m]=clean_group(good)
      if lag==5 and m=='fixed' and label in ['edge0','linear1','pulse']:
       t={'edge0':'exact','linear1':'partial','pulse':'pulse'}[label]
       prev=previous[(previous.method=='lag5')&(previous.amplitude==amp)&(previous.trajectory==t)]
       assert abs(rate(good)-prev.first_clean.item())<1.e-7
       check+=1
      rows.append([lag,m,label,amp,quiet.sum(),rate(quiet),rate(good),rate(bad),rate(quiet&(active>0).any(-1)),np.median(rr[label,amp,m])])
   for label in labels:
    for amp in [2,4]:
     for m in modes[1:]:
      delta=rr[label,amp,m]-rr[label,amp,'fixed']
      paired.append([lag,m,label,amp,delta.mean(),*ci(delta),np.sum(delta>1e-10),np.sum(delta< -1e-10)])
  print('evaluated',lag)
 assert check==6
 save('phase_bg',backs,'lag mode cal_per100 cal_occ joint_per100 joint_occ joint_run_occ step_occ step_per100 cut')
 save('phase',rows,'lag mode trajectory amplitude quiet_trials quiet_rate first_clean wrong_first any_trigger median_run')
 save('phase_pairs',paired,'lag mode trajectory amplitude diff lo hi wins losses')
 print('COMPLETE',check)
if __name__=='__main__':evaluate()

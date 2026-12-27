from fine17 import patterns,curve17
from step17 import *
from phase_eval17 import pool,levels
def limit(z):
 a=z[jc];top=np.sort(a)[::-1]
 for k in range(len(jc)//800,-1,-1):
  cut=top[k]
  if events(jc[a>cut])*1200<=len(jc)*.375:return cut
 raise ValueError()
def run():
 lock=guard('blend')
 grad,floor=gradient();slow=calibration(grad,.0025,.75)
 d=change('pre','robust');cp=criterion(d)
 vp=ids[:,None]-144+np.arange(-2,12)
 rows=[];back=[];delta=[];rates={}
 with np.load(R/'phase5.npz') as ph,np.load(R/'profile_transitionfine.npz') as tr:
  z=np.zeros((n,2,8));z[tr['idx']]=tr['base'];base=np.median(z[jc,1],0)
  def score(x):return x[...,0,:]/np.sqrt(x[...,1,:]+base)
  tp=calibration(score(z),.00125,.375)
  p=np.zeros(n);p[jc]=levels(ph['bg'],'two');p[jt]=levels(ph['late'],'two')
  cut=limit(p);phase=p>cut
  joint=cp[2]|slow[2]|phase|tp[2]
  back.append([*splitmetrics(joint),phase[jt].mean(),tp[2][jt].mean(),eventrate(phase|tp[2],jt),cut])
  oldphase=levels(ph['original'],'two')>cut
  for label in patterns:
   for amp in [2,4]:
    curve=curve17(np.arange(-13,12)*5,label)
    z0,z1,dc=step_data(vp,curve,vec[2:],amp)
    def trend(z):return flags(z[...,0,:]/np.hypot(z[...,1,:],floor),slow)
    bg=cp[2][vp[:,2:]]|(trend(z0)!=0).any(-1)|oldphase|tp[2][vp[:,2:]]
    q0=~bg.any(-1)[:,None]
    c=flags(component(d[vp][:,None]+dc),cp)[...,0]
    f=trend(z1)
    key=label+str(amp)
    trans=flags(score(tr[key][:len(ids)]),tp)
    a,b=pool(ph[key],'two')
    pos=(f>0)|(trans>0)|(a>cut);neg=(f<0)|(trans<0)|(b>cut)
    active=pos.sum(-1)+neg.sum(-1)+(c!=0)
    match=np.take_along_axis(np.where(sign[None,2:,None,None]>0,pos,neg),(ch[2:]-1)[None,:,None,None],axis=-1)[...,0]&(active==1)
    first=(active>0).argmax(-1)
    good=q0&np.take_along_axis(match,first[...,None],axis=-1)[...,0]
    bad=q0&~good&(active>0).any(-1)
    rows.append([label,amp,q0.sum(),rate(q0),rate(good),rate(bad),rate(good&(first<=6)),rate(q0&(active>0).any(-1)),np.sum(clean_group(good)>0)])
  print('evaluated')
 save('blend_bg',back,'cal_per100 cal_occ joint_per100 joint_occ joint_run_occ phase_occ transition_occ fast_per100 phase_cut')
 save('blend',rows,'trajectory amplitude quiet_trials quiet_rate first_clean wrong_first first30 any_trigger runs_any')
 print('COMPLETE')
if __name__=='__main__':run()

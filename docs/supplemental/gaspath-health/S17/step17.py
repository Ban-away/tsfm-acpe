from base17 import *
from timecourse16 import calculate
def differences(v,mode):
 # Last dimension probes, preceding dimension is an eight-point causal history.
 left=v[...,0:3,:] if mode!='adjacent' else v[...,2:5,:]
 right=v[...,5:8,:]
 a=left.mean(-2);b=right.mean(-2);z=b-a
 if mode=='median':z=np.median(right,-2)-np.median(left,-2)
 z=z-component(z)
 if mode!='stable':return z,None
 r0=left-a[...,None,:];r1=right-b[...,None,:]
 var=np.mean(((r0-component(r0))**2+(r1-component(r1))**2)*.5,axis=-2)
 return z,var
def track(j):return temperatures[j[...,None]+np.arange(-7,1)]
temperatures=errors('uncorrected')
def stepstream(mode):
 if mode=='off':return None
 val,var=differences(track(I),mode)
 floor=None
 if var is not None:
  floor=np.median(var[jc],0);assert floor.min()>0
  val/=np.sqrt(var+floor)
 return val,floor
def signed(v):
 t=triple(v)
 return (t>1).astype('b')-(t< -1).astype('b')
def flags(v,params):return signed((v-params[0])/params[1])[...,2:,:]
def setup():
 grad,noise=gradient()
 slow={label:calibration(grad,frac,rate) for label,frac,rate in [('full',.005,1.5),('half',.0025,.75)]}
 fast={}
 for mode in ['adjacent','gap','stable','median']:
  a,floor=stepstream(mode)
  fast[mode]=(calibration(a,.0025,.75),floor)
 return slow,noise,fast
def programs():
 return [('full','off'),('half','off')]+[('half',m) for m in ['adjacent','gap','stable','median']]
def background(slow,fast,com):
 rows=[]
 for cm,(cd,params) in com.items():
  ca=params[2]
  for g,m in programs():
   la=slow[g][2];fa=fast[m][0][2] if m!='off' else np.zeros(n,bool)
   joint=ca|la|fa
   rows.append([cm,g,m,*splitmetrics(joint),ca[jt].mean(),la[jt].mean(),fa[jt].mean(),eventrate(fa,jt),np.sum(joint[ids])])
 return rows
def step_data(vp,profile,vecs,amp):
 # Profile indexed from vp[:,0]-11 onward. Full older reference is untouched.
 tt=vp[...,None]-12*np.arange(24,-1,-1)
 a=hourly('none')[tt]
 factor=amp*np.convolve(profile,np.ones(12)/12,mode='valid')
 change=vecs[:,None,:]*factor[:,None]
 trace=a[:,None]+np.zeros((1,len(vecs),1,1,1))
 trace[:,:,:,-1,:]+=change
 return calculate(a),calculate(trace),change
def run():
 lock=guard('step')
 slow,noise,fast=setup()
 comm={k:change('pre',k) for k in ['original','robust']}
 com={k:(d,criterion(d)) for k,d in comm.items()}
 save('background',background(slow,fast,com),'common slope step cal_per100 cal_occ joint_per100 joint_occ joint_run_occ common_occ slow_occ step_occ step_per100 terminal_bg')
 rows=[];probe=[];rr={};pairs=[]
 for pattern,shift in [('step',144),('earlier',216),('later',72),('pulse',144)]:
  vp=ids[:,None]-shift+np.arange(-2,12)
  assert (s[vp[:,0]-299]==s[ids]).all()
  profile=(np.arange(-13,12)>=0).astype(float)
  if pattern=='pulse':profile[14:]=0
  base=track(vp)
  acts=profile[np.arange(14)[:,None]+np.arange(4,12)]
  for amp in [2,4]:
   vecs=vec if pattern=='step' else vec[2:]
   signs=sign if len(vecs)==18 else sign[2:]
   targets=ch if len(vecs)==18 else ch[2:]
   z0,z1,dc=step_data(vp,profile,vecs,amp)
   def trend(z):return z[...,0,:]/np.hypot(z[...,1,:],noise)
   S={g:flags(trend(z1),params) for g,params in slow.items()}
   F={'off':np.zeros_like(S['half'])}
   raw=base[:,None]+amp*acts[:,:,None]*vecs[:,None,None,:]
   for m,(params,floor) in fast.items():
    u,r=differences(raw,m)
    if r is not None:u/=np.sqrt(r+floor)
    F[m]=flags(u,params)
   for cm,(cd,cp) in com.items():
    c=flags(component(cd[vp][:,None]+dc),cp)[...,0]
    for g,m in programs():
     f=S[g];q0=F[m]
     # Freeze the original one-hour counterfactual, including the first 2 history points.
     j=vp[:,2:]
     slow0=(flags(trend(z0),slow[g])!=0).any(-1)
     assert np.array_equal(slow0[valid[j]],slow[g][2][j][valid[j]])
     original=cp[2][j]|slow0
     if m!='off':original|=fast[m][0][2][j]
     quiet=~original.any(1)[:,None]
     pos=np.concatenate([(c>0)[...,None],(f>0)|(q0>0)],-1)
     neg=np.concatenate([(c<0)[...,None],(f<0)|(q0<0)],-1)
     active=pos.sum(-1)+neg.sum(-1)
     hit=np.take_along_axis(np.where(signs[None,:,None,None]>0,pos,neg),targets[None,:,None,None],axis=-1)[...,0]&(active==1)
     first=(active>0).argmax(-1)
     correct=np.take_along_axis(hit,first[...,None],axis=-1)[...,0]
     good=quiet&correct;bad=quiet&~correct&(active>0).any(-1)
     for label,sl in [('single',targets!=0),('common',targets==0)]:
      if not sl.any():continue
      vec0=clean_group(good[:,sl])
      rr[pattern,amp,label,cm,g,m]=vec0
      def metric(x):return rate(x[:,sl])
      rows.append([pattern,amp,label,cm,g,m,quiet.sum(),rate(quiet),vec0.mean(),metric(bad),metric(good&(first<=3)),metric(good&(first<=6)),metric(quiet&hit.any(-1)),metric(quiet&(active>0).any(-1)),np.median(vec0),np.sum(vec0>0)])
     if pattern=='step':
      for j in range(1,9):probe.append([amp,cm,g,m,j,*((avg@good[:,targets==j]).mean(0))])
  print('evaluated',pattern)
 for key,z in rr.items():
  pattern,amp,label,cm,g,m=key
  if m=='off':continue
  for ctrl in ['full','half']:
   delta=z-rr[pattern,amp,label,cm,ctrl,'off']
   pairs.append([pattern,amp,label,cm,m,ctrl,delta.mean(),*ci(delta),np.sum(delta>1e-10),np.sum(delta< -1e-10)])
 save('jumps',rows,'pattern amplitude target common slope step quiet_trials quiet_rate first_clean wrong_first first15 first30 any_correct any_trigger median_run runs_any')
 save('jump_probes',probe,'amplitude common slope step probe positive negative')
 save('jump_pairs',pairs,'pattern amplitude target common step baseline diff lo hi wins losses')
 print('COMPLETE')
if __name__=='__main__':run()

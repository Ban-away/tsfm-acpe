from profile17 import patterns,windows,matrix,curve17
from step17 import *
def results(c,f,p,orig):
 pos=(f>0)|(p>0);neg=(f<0)|(p<0)
 active=pos.sum(-1)+neg.sum(-1)+(c!=0)
 match=np.take_along_axis(np.where(sign[None,2:,None,None]>0,pos,neg),(ch[2:]-1)[None,:,None,None],axis=-1)[...,0]&(active==1)
 first=(active>0).argmax(-1)
 good=(~orig.any(-1)[:,None])&np.take_along_axis(match,first[...,None],axis=-1)[...,0]
 bad=(~orig.any(-1)[:,None])&~good&(active>0).any(-1)
 return good,bad,first,match[:,:,-1]&~orig[:,None,-1]
def validate(data,style,vp):
 A=matrix(style);B=np.stack([np.ones_like(A),A],axis=-1).transpose(1,0,2)
 pinv=np.linalg.pinv(B)
 checks=0;worst=0.
 for lab in ['edge0','linear1','linear15','thermal15','pulse']:
  z=data[lab+'4']
  for i in [0,53,112,168,len(vp)-1]:
   for jj in [0,3,7,12]:
    for l in [2,6,13]:
     ix=q[vp[i,l]]+np.arange(-69,1)
     raw=y[ix,:1]+y[ix,3:]+4*curve17(np.arange(-69,1)+5*(l-2),lab)[:,None]*vec[jj+2]
     u=raw-raw.mean(0);u-=np.median(u,axis=1,keepdims=True)
     fit=pinv@u;err=((B@fit-u)**2).mean(1)
     pos=err.argmin(0);b=fit[pos,1,np.arange(8)];r=err.min(0)
     diff=np.abs(np.stack([b,r])-z[i,jj,l])
     assert diff.max()<1e-7,(lab,i,jj,l,diff.max())
     worst=max(worst,diff.max());checks+=diff.size
 return [style,checks,worst<1e-7]
def run():
 lock=guard('profile_eval')
 js,ext,vp=windows()
 d=change('pre','robust');cp=criterion(d)
 grad,noise=gradient();slow=calibration(grad,.0025,.75)
 def trend(z):return flags(z[...,0,:]/np.hypot(z[...,1,:],noise),slow)
 cache={};rows=[];backs=[];ramps=[];audit=[];probes=[]
 for lab in patterns:
  profile=curve17(np.arange(-13,12)*5,lab)
  for amp in [2,4]:
   z0,z1,dc=step_data(vp,profile,vec[2:],amp)
   bg=cp[2][vp[:,2:]]|(trend(z0)!=0).any(-1)
   c=flags(component(d[vp][:,None]+dc),cp)[...,0]
   cache[lab,amp]=bg,c,trend(z1)
 for style in ['abrupt','transition']:
  with np.load(R/f'profile_{style}.npz') as ff:
   assert np.array_equal(ff['starts'],vp[:,2])
   audit.append(validate(ff,style,vp))
   z=np.zeros((n,2,8));z[ff['idx']]=ff['base']
   floor=np.median(z[jc,1],0)
   def score(x):return x[...,0,:]/np.sqrt(x[...,1,:]+floor)
   fast=calibration(score(z),.0025,.75)
   joint=cp[2]|slow[2]|fast[2]
   met=splitmetrics(joint)
   for part,a in [('main',jt),('short',js)]:
    if part=='short':
     h=hourly('none')
     t=calculate(h[a[:,None,None]+np.arange(-2,1)[:,None]-np.arange(24,-1,-1)*12])
     alert=cp[2][a]|(trend(t)!=0).any((1,2))|fast[2][a]
     evc=events(a[alert])
    else:alert=joint[a];evc=events(a[alert])
    backs.append([style,part,len(a)/12,len(set(s[a])),*met[:2],evc,evc*1200/len(a),alert.mean(),fast[2][a].mean(),eventrate(fast[2],a)])
   for (lab,amp),(bg,c,fs) in cache.items():
    orig=bg|fast[2][vp[:,2:]]
    p=flags(score(ff[lab+str(amp)]),fast)
    good,bad,first,terminal=results(c,fs,p,orig)
    for part,sl in [('main',slice(0,len(ids))),('short',slice(len(ids),None))]:
     groups=s[vp[sl,2]]
     def r(x):return by(x[sl],groups).mean()
     rows.append([style,part,lab,amp,len(groups),len(set(groups)),(~orig[sl].any(-1)).sum(),r(~orig.any(-1)),r(good),r(bad),r(good&(first<=6)),r(terminal)])
     if part=='main':
      vec0=avg@good[:len(ids)]
      for j in range(8):probes.append([style,lab,amp,j+1,*vec0[:,j*2:j*2+2].mean(0)])
   if style=='transition':
    j=ids[:,None]+np.arange(-289,1)
    h=hourly('none');a=np.concatenate([calculate(h[t[:,:,None]-np.arange(24,-1,-1)*12]) for t in np.array_split(j,10)])
    orig=cp[2][j[:,2:]]|(trend(a)!=0).any(-1)|fast[2][j[:,2:]]
    for amp in [2,4]:
     rise=np.maximum(0,1+(np.arange(-289,1)[:,None]+np.arange(-11,1))/288).mean(1)
     c=flags(component(d[j][:,None]+amp*rise[:,None]*vec[2:,None,:]),cp)[...,0]
     with np.load(S16/'path_none.npz') as prev:fs=trend(prev['v'+str(amp)])
     p=flags(score(ff['slow'+str(amp)]),fast)
     good,bad,first,terminal=results(c,fs,p,orig)
     ramps.append([amp,(~orig.any(-1)).sum(),rate(good),rate(bad),rate(terminal)])
   print('verified',style)
 save('profile_bg',backs,'model part hours runs cal_per100 cal_occ joint_events joint_per100 joint_occ step_occ step_per100')
 save('profile',rows,'model part trajectory amplitude trials runs quiet_trials quiet_rate first_clean wrong_first first30 terminal')
 save('profile_probes',probes,'model trajectory amplitude probe positive negative')
 save('profile_ramp',ramps,'amplitude quiet_trials first_clean wrong_first terminal')
 save('profile_audit',audit,'model scalar_checks within_tolerance')
 print('COMPLETE')
if __name__=='__main__':run()

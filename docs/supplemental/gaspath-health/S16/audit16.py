"""Independent CPU reconstruction, operating strata and recalibration audit."""
from base16 import *
def verify(k):
 a=direct(k);results=[]
 for h in [24,48]:
  with np.load(R/f'{k}.npz') as ff:
   for label in shapes:
    subset=np.array([0,24,55,96,132,168])
    target=ids[subset]
    tt=np.arange(-589,1)
    if label=='sigmoid':
     z=np.interp(tt,[-288,0],[0,1]);u=3*z*z-2*z**3
    elif label=='step':u=(tt>=-144).astype(float)
    elif label=='fast':u=np.interp(tt,[-144,0],[0,1])
    else:
     p=dict(new=0,half=.5,plateau=1)[label]
     u=np.interp(tt,[-576,-301,-288,0],[0,p,p,1])
    for amp in [2,4]:
     xx=a[target[:,None]+tt][:,None]+amp*vec[None,:,None,:]*u[None,None,:,None]
     mat=np.stack([np.ones(h+1),np.arange(h+1)/h],axis=1)
     for l in range(3):
      t0=l+12*(48-h)
      assert tt[t0+12*(h+1)-1]==l-2
      y0=xx[:,:,t0:t0+12*(h+1)].reshape(len(target),18,h+1,12,8).mean(3)
      x0=y0-y0.mean(2,keepdims=True);x0-=np.median(x0,axis=3,keepdims=True)
      fitv=np.linalg.pinv(mat)@x0
      r=np.sqrt(np.mean((x0-mat@fitv)**2,axis=2))
      end=y0[:,:,-1]-y0[:,:,0];end-=np.median(end,axis=2,keepdims=True)
      real=ff[f'{label}{h}_{amp}'][subset,:,l]
      diff=abs(real-np.stack([end,fitv[:,:,1],r],2))
      assert diff.max()<1.e-8,(label,h,l,diff.max())
      results.append(diff.size)
 return sum(results)
def calib(z,l):
 mu=np.median(z[l],0);sig=1.4826*np.median(abs(z[l]-mu),0)
 strength=abs(triple((z-mu)/sig)).max(1);top=np.sort(strength[l])[::-1]
 for k in range(len(l)//200,-1,-1):
  cut=top[k]
  if events(l[strength[l]>cut])*1200<=len(l)*1.5:break
 return mu,sig*cut,strength>cut
def run():
 lock16=guard('audit')
 audit=[];rows=[];summary=[];curves={};rates=[]
 d=hourly('pre');c=d-np.roll(d,288,0)
 span=np.ptp(x[q[jt[:,None]-np.arange(289)],1],axis=1)
 old=pd.read_csv(D/'pair_replay.csv')
 for k in ['none','pre']:
  count=verify(k);audit.append([k,count,True])
  with np.load(R/f'{k}.npz') as file:
   z=np.zeros((n,3,8));z[file['idx']]=file['bg24']
   inj={amp:file[f'new24_{amp}'] for amp in [2,4]}
  for drop in [None,*np.unique(s[jc])]:
   l=jc if drop is None else jc[s[jc]!=drop]
   cm,cw,ca=calib(component(c),l)
   floor=np.median(z[l,2],0)
   mu,w,alarm=calib(z[:,1]/np.hypot(z[:,2],floor),l)
   bg=alarm|ca
   assert bg[l].mean()<=.01 and events(l[bg[l]])*1200<=3*len(l)
   vals=[bg[jt].mean(),alarm[jt].mean()]
   for amp in [2,4]:
    r=inject('new',24);change=(r[:,-1]-r[:,0])[None,:,None]*vec[:,None,:]
    cmf=asflags((component(c[ix][:,None]+change*amp)-cm)/cw)
    u=inj[amp];lf=asflags((u[:,:,:,1]/np.hypot(u[:,:,:,2],floor)-mu)/w)
    out=np.concatenate([cmf,lf],-1)
    hit=((out[:,np.arange(18),ch]==sign)&((out!=0).sum(2)==1)&~bg[ids,None])[:,2:]
    trial=hit.mean(1);value=(avg@trial).mean();vals.append(value)
    if drop is None:
     ref=old[(old.model==k)&(old.amplitude==amp)&(old.method=='adjusted')&(old.limit==.005)&(old.target=='single')&(old.path=='new')]
     assert abs(value-ref.rate.item())<1.e-7
     for name,subset in [('quiet',span<100),('vary',span>=100)]:
      j=jt[subset];a=subset[np.searchsorted(jt,ids)]
      rows.append([k,name,amp,len(j),len(set(s[j])),alarm[j].mean(),bg[j].mean(),a.sum(),len(set(group[a])),by(trial[a],group[a]).mean(),trial[a].mean()])
   curves.setdefault(k,[]).append(vals)
  print('verified',k,count)
 for k in curves:
  a=np.array(curves[k]);b=np.array(curves['pre'])
  for i,name in enumerate(['background','local','new2','new4']):
   delta=a[1:,i]-b[1:,i];u=a[1:,i]
   summary.append([k,name,a[0,i],u.min(),np.median(u),u.max(),delta.min(),delta.max(),(delta>1e-8).sum(),(delta< -1e-8).sum()])
 save('strata',rows,'model group amplitude points runs local joint trials trial_runs rate pooled')
 save('recalibration',summary,'model metric original low median high minus_pre_low minus_pre_high higher lower')
 save('verification',audit,'model scalar_checks within_tolerance')
 print('COMPLETE')
if __name__=='__main__':run()

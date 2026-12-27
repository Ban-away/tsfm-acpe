from base18 import *
def avg0(a,w):
 b=np.zeros_like(a);b[w-1:]=np.lib.stride_tricks.sliding_window_view(a,w,axis=0).mean(-1)
 return b
def run():
 lock=guard('early')
 with np.load(R/'focused_seconds.npz') as data:anchor=int(data['anchor'])
 i=np.searchsorted(q,anchor);dt=q-anchor
 T=errors('uncorrected');pred=get_base('pre')
 d=component(change('pre','robust'))
 cp=calibration(d,.005,1.5)
 configs=[(6,3),(12,3),(36,12),(72,12),(288,12)]
 rows=[];sens=[];overlap=[]
 h=ids-144
 for gap,win in configs:
  minimum=gap+win+1
  c=I[cal&(age>=minimum)];t=I[te&(age>=minimum)]
  assert (s[t]==s[t-minimum]).all() and (s[c]==s[c-minimum]).all()
  mech=avg0(y[q,1:3]-pred[:,1:3],win)
  mech=mech-np.roll(mech,gap,0)
  ma,mb,mc=calibration(mech,.005,1.5,c)
  for kind in ['direct','pre']:
   temp=avg0(T if kind=='direct' else T-pred[:,:1],win)
   diff=component(temp-np.roll(temp,gap,0))
   mu,w,alarm=calibration(diff,.005,1.5,c)
   window=t[(s[t]==s[i])&(dt[t]>=0)&(dt[t]<1440)]
   alert=window[alarm[window]]
   first=dt[alert[0]] if len(alert) else -1
   mech_window=window[mc[window]]
   baseline=t[(s[t]==s[i])&(dt[t]>=-60)&(dt[t]<0)]
   early=t[age[t]<301]
   rows.append([kind,gap*5,win,len(c)/12,len(t)/12,len(set(s[t])),w.item(),alarm[c].mean(),eventrate(alarm,c),alarm[t].mean(),eventrate(alarm,t),len(early)/12,alarm[early].mean() if len(early) else -1,dt[window[0]],first,len(baseline),alarm[baseline].sum(),len(alert),np.sum(dt[alert]<60),dt[mech_window[0]] if len(mech_window) else -1,np.sum(alarm[window]&mc[window])])
   # Effect of fixed short screen only during lack of full 24-hour history.
   if gap<288:
    js=t[age[t]>=301];ss=np.zeros(n,bool);ss[early]=alarm[early];ss[js]=cp[2][js]
    overlap.append([kind,gap*5,len(t)/12,ss[t].mean(),eventrate(ss,t),ss[early].sum(),ss[js].sum(),np.sum(ss[window]&(dt[window]<60))])
   for label in ['step','linear30','linear24h']:
    j=h[:,None]+np.arange(-2,12)
    def profile(offset):
     r=offset[:,None]-np.arange(win)
     if label=='step':return (r>=0).mean(1)
     return np.clip((r+(.5 if label=='linear30' else 0))/(6 if label=='linear30' else 288),0,1).mean(1)
    if label=='linear24h':
     j=ids[:,None]+np.arange(-2,1);u=np.arange(-2,1)+288
    else:u=np.arange(-2,12)
    assert (age[j[:,2]]>=minimum).all()
    rise=profile(u)-profile(u-gap)
    for amp in [2,4,10,20]:
     v=diff[j,0][:,None,:]+amp*np.array([1,-1])[None,:,None]*rise
     f=triple(((v-mu)/w)[...,None])[:,:,2:,0]
     firstflag=np.take_along_axis(f,(abs(f)>1).argmax(-1)[...,None],axis=-1)[...,0]
     clean=~alarm[j[:,2:]].any(1)[:,None]
     ok=(firstflag*np.array([1,-1])>1)&clean
     sens.append([kind,gap*5,label,amp,len(ids),clean.sum(),rate(ok)])
  print('evaluated',gap)
 save('history',rows,'method lag_minutes samples cal_hours late_hours runs half_width cal_occ cal_per100 occ per100 extra_hours extra_occ eligible_after first_after prior_points prior_flags flags_day flags_hour mechanical_first both_day')
 save('history_replay',sens,'method lag_minutes path amp trials quiet_trials first_correct')
 save('fallback',overlap,'method lag_minutes hours occupancy per100 early_hits later_hits focus_first_hour')
 print('COMPLETE')
if __name__=='__main__':run()

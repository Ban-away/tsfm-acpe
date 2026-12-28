"""Run from existing server workspace with S10 and S22 on PYTHONPATH. Read-only aggregate diagnostics."""
from combine22 import *
from monitor22 import vec,score,quantile,correction
def audit(h):
 ids,w,z,y,g,f=get(h);k=h//16;tr=f==0;c=f==1;b=f==2
 out=np.load(R/('all%d.npz'%h));assert np.array_equal(out['ids'],ids)
 src=np.load(R/'triple0.npz');ix=np.searchsorted(src['ids'],ids)
 assert np.array_equal(src['ids'][ix],ids)
 v=src['values'][ix,:k].astype(float)
 # Reconstruct the existing closed form readout without updating any checkpoint or threshold.
 extra,_=stats(features(w,z),y,g,f,v)
 pred=fork(extra,out['physics'],v)
 e=np.delete(unpack(y)-unpack(pred),2,axis=2)
 r=correction(k,.2)@e;a=vec(r)
 mu=np.median(a[tr],0);sd=np.maximum(1.4826*np.median(abs(a[tr]-mu),axis=0),[.1,.01]+[.01]*9)
 s=score((a-mu)/sd);scores=[]
 for sl in [slice(0,2),slice(2,3),slice(3,11)]:
  o=abs(s[:,:,sl]).max((1,2))
  scores.append(o/quantile(o[c],g[c],.90))
 Q=np.array(scores).T;cut=quantile(Q[c].max(1),g[c],.95)
 flags=Q>cut;confirm=flags.any(1)
 for iflag,part in [(c,'cal'),(b,'late')]:
  table=pd.read_csv(D/'attention_monitor.csv')
  expected=table[(table.seconds==h)&(table.model=='triple')][('calibration' if part=='cal' else 'late')].iloc[0]
  assert abs(meanby(confirm[iflag],g[iflag]).mean()-expected)<1.e-7
 std=w[:,:64,1].std(1);prev=np.ptp(w[:,:64,0],1)>1
 lim=np.median(std[tr]);high=std>lim
 lag=abs(w[:,-5:,1]-w[:,-5:,0]).mean(1)>100
 ratio=abs(w[:,64:,1]-w[:,:64,1].mean(1,keepdims=True)).max(1)/np.maximum(std,1e-5)
 mae=abs(e[:,:,2:]).mean((1,2));base=losses(y,out['multi_power0'])[:,-1]
 print('h,fit_threshold',h,lim)
 for period,flag in [('fit',tr),('cal',c),('late',b)]:
  print('period preSD zpeak zeroSD prevCmd terminalGap',period,np.round([np.median(std[flag]),np.median(ratio[flag]),sum(std[flag]==0),sum(prev[flag]),sum(lag[flag])],3))
  if period=='fit':continue
  for tag,sub in [('all',flag),('low',flag&~high),('high',flag&high),('prior',flag&prev),('flat',flag&~prev),('gap',flag&lag),('follow',flag&~lag)]:
   if not sum(sub):continue
   v0=meanby(np.column_stack([confirm,flags,mae,base])[sub],g[sub]).mean(0)
   print(period,tag,sum(sub),len(set(g[sub])),sum(confirm[sub]),'bg/M/C/L/MAE/old',np.round(v0,4))
 if h==96:
  # Check mean absolute residual by block.
  print('late common absolute residual by block',np.round(abs(a[b,:,2]).mean(0),3))
 late=f==2
 flagA=late&prev
 flagB=late&~prev
 dif=mae-base
 print('all events with prior 32s command range over 1',np.sum(np.ptp(w[:,32:64,0],1)>1),'events with at least 60kW history range',sum(late&(np.ptp(w[:,:64,0],1)>=60)))
 for name,sub in [('prior',flagA),('quiet',flagB)]:
  av=meanby(dif[sub],g[sub]);rng=np.random.default_rng(907)
  print('paired',h,name,len(av),sum(av<0),av.mean(),np.quantile(rng.choice(av,(5000,len(av))).mean(1),[.025,.975]))
 groups=np.intersect1d(g[flagA],g[flagB])
 difs=[]
 for gi in groups:
  l=(g==gi)&flagA;u=(g==gi)&flagB
  difs.append([dif[l].mean()-dif[u].mean(),confirm[l].mean()-confirm[u].mean(),mae[l].mean()-mae[u].mean()])
 if len(difs):
  t=np.array(difs)
  print('within effect confirmation mae',len(t),t.mean(0),np.quantile(t[np.random.default_rng(907).integers(len(t),size=(5000,len(t)))].mean(1),[.025,.975],axis=0))
 # Measure the covariate and direction mix, including the preceding thermal trend.
 for k0,sel in [('prior',flagA),('quiet',flagB)]:
  th=abs(w[:,56:64,9].mean(1)-w[:,32:40,9].mean(1))
  print('change amplitude,up,prior heat, power SD, power standardized peak',k0,np.round([np.median(abs(tb.step.values[ids[sel]])),np.mean(tb.step.values[ids[sel]]>0),np.median(th[sel]),np.median(std[sel]),np.median(ratio[sel])],3))
 for name,sub in [('prior',flagA),('quiet',flagB)]:
  for tag,dir0 in [('up',tb.step.values[ids]>0),('down',tb.step.values[ids]<0)]:
   mask=sub&dir0
   if mask.any():print(h,name,tag,sum(mask),len(set(g[mask])),meanby(dif[mask],g[mask]).mean().round(4))

 delta=tb.step.values[ids]
 hist_range=np.ptp(w[:,:64,0],1)
 previous=w[:,63,0]-w[:,0,0]
 pretrend=w[:,56:64,9].mean(1)-w[:,32:40,9].mean(1)
 dabs=abs(pretrend)
 for name,sub in [('atleast60',late&(hist_range>=60)),('prior_same',flagA&(previous*delta>0)),('prior_reverse',flagA&(previous*delta<0)),('prior_200',flagA&(np.abs(delta)==200)),('quiet_200',flagB&(np.abs(delta)==200))]:
  if not sub.any():continue
  vals=meanby(np.stack([base,mae,dif,confirm,previous*pretrend>0,dabs],1)[sub],g[sub])
  print('detail',h,name,sum(sub),len(vals),vals.mean(0).round(4))
 for key in ['command','both']:
  difset=[];block=[];nleft=nright=0
  for size in np.intersect1d(delta[flagA],delta[flagB]):
   candidates=(delta==size)
   for gi in np.unique(g[candidates&late]) if key=='both' else [None]:
    su=candidates&(g==gi) if gi is not None else candidates
    l=flagA&su;u=flagB&su
    if not l.any() or not u.any():continue
    tmp=np.column_stack((dif,mae,confirm,dabs))
    difset.append(meanby(tmp[l],g[l]).mean(0)-meanby(tmp[u],g[u]).mean(0));block.append(gi if gi is not None else size)
    nleft+=l.sum();nright+=u.sum()
  if difset:
   vals=meanby(np.array(difset),np.array(block))
   print('matched',h,key,nleft,nright,len(vals),len(difset),vals.mean(0).round(4),np.quantile(vals[np.random.default_rng(907).integers(len(vals),size=(5000,len(vals)))].mean(1),[.025,.975],axis=0).round(4))

 # Last command move observable only before t0; test for continuing response
 step_index=np.arange(1,64)
 moved=np.abs(np.diff(w[:,:64,0],axis=1))>1
 age=64-(moved*step_index).max(1)
 for name,sub in [('prior',flagA),('quiet',flagB)]:
  inc=(z[:,56:64,:3].mean(1)-z[:,32:40,:3].mean(1))*np.sign(delta)[:,None]
  print('slope by sign',h,name,np.median(inc[sub],axis=0).round(3),sum(sub&(inc[:,2]>0)),sum(sub),np.quantile(age[sub],[.25,.5,.75]))
 print('lead and time',h,sum(flagA&((previous*delta)>0)),sum(flagA&((previous*delta)<0)),sum(flagA&(previous==0)))
 # Partition and contemporaneous support.
 t=tb.time.values[ids].astype("datetime64[s]").astype("int64")
 print('paired fit counts',h,[(int(sum((f==i)&prev)),len(set(g[(f==i)&prev])),int(sum((f==i)&~prev)),len(set(g[(f==i)&~prev]))) for i in range(3)])
 # Count shared starts of the two horizon selections.
 if h==32:
  sub=late&np.isin(ids,thin(96))
  print('intersection 32 with 96',sum(sub),len(set(g[sub])),sum(confirm[sub]),meanby(confirm[sub],g[sub]).mean())

 for flagId in [0,1,2]:
  for state,sub0 in [('prior',prev),('quiet',~prev)]:
   sub=sub0&(f==flagId)
   inc=(z[:,56:64,:3].mean(1)-z[:,48:56,:3].mean(1))*np.sign(delta)[:,None]
   absolute=abs(w[:,56:64,1]-w[:,56:64,0]).mean(1)
   print('near',h,flagId,state,np.median(inc[sub],axis=0).round(3),sum(sub&(inc[:,2]>0)),sum(sub),np.round(np.median(absolute[sub]),2))
 # Compare role-weighted and baseline errors in each history stratum
 for name,sub in [('prior',flagA),('quiet',flagB)]:
  tb0=abs(y[:,:,2]-pred[:,:,2]).mean(1)
  loc0=abs(y[:,:,3:]-pred[:,:,3:]).mean((1,2))
  tb1=abs(y[:,:,2]-out['multi_power0'][:,:,2]).mean(1)
  loc1=abs(y[:,:,3:]-out['multi_power0'][:,:,3:]).mean((1,2))
  print('mean_local',h,name,meanby(np.stack([tb1,tb0,loc1,loc0],1)[sub],g[sub]).mean(0).round(4))

 return ids
if __name__=='__main__':
 allids=np.union1d(audit(32),audit(96));gx=tb.seg.values[allids]
 t0=tb.time.values[allids].astype('datetime64[s]').astype("int64")-28800
 for h in (32,96):
  old=np.load('runs/s19_codex/set%d.npz'%h)['a']
  u=old[:,0,None]-t0
  ok=~np.isin(old[:,1],gx)
  overlap=(u<(np.where(np.isin(allids,thin(96)),96,32)+64)[None,:])&(u>=-(h+64))
  for sel in (np.ones(len(old),bool),old[:,2]==2):
   print('S19 h/events/same/overlap/novel_events/novel_groups',h,sum(sel),sum((u[sel]==0).any(1)),sum(overlap[sel].any(1)),sum(sel&ok),len(set(old[sel&ok,1])))

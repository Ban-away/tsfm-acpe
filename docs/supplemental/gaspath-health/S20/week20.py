from speed20 import *
def main():
 lock=guard('week')
 a,h,T=load();ids=np.load(R/'stable.npz')['ids']
 idx=np.load(R/'trials.npz')['idx'];p=idx[:,1]
 z=np.searchsorted(a[:,4],a[p,4]-168*60,side='right')-1
 ok=(z>=0)&(a[z,0]==a[p,0])&(a[p,4]-a[z,4]<=60*174)
 win=[];old=[];use=[]
 for i in np.flatnonzero(ok):
  j=p[i];dt=a[j,4]-a[:,4];b=a[j,0]==a[:,0]
  r=np.flatnonzero(b&(dt>=0)&(dt<=720));l=np.flatnonzero(b&(dt>=7200)&(dt<=10080))
  if len(r)>=4 and len(l)>=8:win.append(r);old.append(l);use.append(i)
 idx=idx[use];z=z[use];j=idx[:,1];g=a[j,0];cal=a[j,3]==1;te=~cal
 for r in [z,*idx.T,*win,*old]:
  assert np.min(ids[r])>=5
 original=np.load('runs/sec_v5/base.npz')
 all_ids=ids[np.unique(np.concatenate([z,*idx.T,*win,*old]))]
 valid=(original['s'][all_ids]==original['s'][all_ids-5])&(original['tm'][all_ids]-original['tm'][all_ids-5]==25)
 print('invalid history',sum(~valid))
 if not valid.all():
  bad=np.isin(ids,all_ids[~valid]);m=(~bad[z])&(~bad[idx].any(1))&np.array([not bad[v].any() and not bad[u].any() for u,v in zip(win,old)])
  idx=idx[m];z=z[m];j=idx[:,1];g=a[j,0];cal=a[j,3]==1;te=~cal
  old=[v for v,k in zip(old,m) if k];win=[v for v,k in zip(win,m) if k]
 sparse=[]
 for i in np.flatnonzero(te):
  if not sparse or a[j[i],4]-a[j[sparse[-1]],4]>=10800 or g[i]!=g[sparse[-1]]:sparse.append(i)
 tests={'all':np.flatnonzero(te),'separated':np.array(sparse)}
 print('coverage',cal.sum(),len(set(g[cal])),[(len(ix),len(set(g[ix]))) for ix in tests.values()])
 def avg(v,ix):return np.array([v[t].mean(0) for t in ix])
 def profile(hour):
  def shift(t):
   x=a[t,4]-a[j,4].reshape((len(j),)+(1,)*(t.ndim-1))
   return np.clip(1+(x[...,None]+np.arange(-29,1))/(60*hour),0,1).mean(-1)
  end=shift(idx[:,:2])
  def part(ix):
   return np.array([np.clip(1+(a[v,4,None]-a[k,4]+np.arange(-29,1))/(60*hour),0,1).mean() for k,v in zip(j,ix)])
  return np.stack([end-shift(idx[:,3])[:,None],end-shift(z)[:,None],np.repeat((part(win)-part(old))[:,None],2,axis=1)],1)
 prof={hr:profile(hr) for hr in [24,72,168]}
 pred={'raw':np.zeros(len(a)),**light(a,h,T)}
 for k in ['pre','shortOnly','rand1','rand2','rand3']:pred[k]=common_model(k,ids)
 bg=[];res=[];rates={};comparisons=[]
 for k,v in pred.items():
  b=T-v[:,None]
  obs=np.stack([np.median(b[idx[:,:2]]-b[idx[:,3,None]],axis=2),np.median(b[idx[:,:2]]-b[z,None],axis=2),np.repeat(np.median(avg(b,win)-avg(b,old),1)[:,None],2,axis=1)],1)
  scores=confirm(obs);th=np.quantile(abs(scores[cal]),.95,axis=0,method='higher')
  combo=np.quantile((abs(scores[cal][:,[0,2]])/th[[0,2]]).max(1),.95,method='higher')
  for rule,lim in [('day',[th[0],np.inf,np.inf]),('week',[np.inf,th[1],np.inf]),('average',[np.inf,np.inf,th[2]]),('joint',[th[0]*combo,np.inf,th[2]*combo])]:
   t=np.array(lim);alarm=(abs(scores)>t).any(1)
   bg.append([k,rule,*np.where(np.isfinite(t),t,0),cal.sum(),len(set(g[cal])),te.sum(),len(set(g[te])),alarm[cal].mean(),alarm[te].mean(),by(alarm[te],g[te]).mean()])
   for hr,shift in prof.items():
    for amp in [2,4]:
     good=[]
     for s in [-1,1]:
      resp=confirm(obs*s+amp*shift)
      good.append((~alarm)&(resp>t).any(1)&~(resp< -t).any(1))
     for sample,ii in tests.items():
      y=np.mean(good,0)[ii];r=by(y,g[ii]);rates[k,rule,amp,hr,sample]=r
      res.append([sample,k,rule,amp,hr,len(ii),len(r),by(alarm[ii],g[ii]).mean(),r.mean(),y.mean()])
 for (k,rule,amp,hr,sample),v in rates.items():
  if k!='pre':continue
  for method,kind in [('pre','day'),('linear',rule),('shortOnly',rule),('random',rule)]:
   base=rates[method,kind,amp,hr,sample] if method!='random' else np.mean([rates['rand'+str(t),kind,amp,hr,sample] for t in [1,2,3]],0)
   d=v-base
   ci=np.quantile(np.random.default_rng(2020).choice(d,(5000,len(d))).mean(1),[.025,.975])
   comparisons.append([sample,rule,amp,hr,method,kind,len(d),sum(d>0),d.mean(),*ci])
 write('week_bg',bg,'method rule cut_day cut_week cut_average cal_windows cal_segments windows segments calibration pooled background')
 write('week',res,'sample method rule amplitude hours windows segments background success pooled')
 write('week_pairs',comparisons,'sample rule amplitude hours baseline base_rule segments wins delta low high')
 cache('week',j=j,z=z,idx=idx,sparse=sparse)
 print('COMPLETE')
if __name__=='__main__':main()

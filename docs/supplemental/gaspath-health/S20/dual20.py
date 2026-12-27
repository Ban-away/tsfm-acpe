from base20 import *
def sample(a):
 ii=np.flatnonzero((a[:,3]>0)&(a[:,4]-a[:,1]>=48*60+63))
 ii=ii[(a[ii,0]==a[ii-1,0])&(a[ii,4]-a[ii-1,4]<=120)]
 arr=[ii-1,ii]
 for lag in (180,1440):
  arr.append(np.searchsorted(a[:,4],a[ii,4]-lag,side='right')-1)
 idx=np.stack(arr,1)
 m=(idx[:,3]>=0)&(a[ii,4]-a[idx[:,3],4]<=1560)&(a[ii,4]-a[idx[:,2],4]<=300)&(a[ii,0]==a[idx[:,3],0])
 idx=idx[m]
 assert (a[idx,0]==a[idx[:,1],None,0]).all()
 assert np.min(a[idx[:,0],4]-a[idx[:,2],4])>=60
 return idx
def profile(idx,a):
 start=a[idx[:,1],4]-a[idx[:,3],4]
 m=a[idx[:,1],3]==2
 p=[]
 for i in np.flatnonzero(m):
  if not p or a[idx[i,1],0]!=a[idx[p[-1],1],0] or a[idx[i,1],4]-a[idx[p[-1],1],4]>=1800:p.append(i)
 return np.array(p)
def calc(Y,idx):
 v=Y[idx[:,:2]][:,None,:,:]-Y[idx[:,2:]][:,:,None,:]
 return np.median(v,-1,keepdims=True),loc(v)
def common_model(k,ids):
 with np.load(f'runs/s18_codex/base_{k}.npz') as z:
  assert np.array_equal(z['idx'],np.arange(len(z['pred'])))
  p=z['pred'][:,0]
 return p[ids[:,None]+np.arange(-5,1)].mean(1)
def confirm(v):
 return np.maximum(v.min(2),0)-np.maximum((-v).min(2),0)
def main():
 lock=guard('dual')
 a,h,T=load();ids=np.load(R/'stable.npz')['ids']
 u=np.load('runs/sec_v5/base.npz')
 assert np.array_equal(u['s'][ids],a[:,0]) and np.array_equal(u['tm'][ids],a[:,4])
 valid=(ids>=5)&(u['s'][ids-5]==a[:,0])&(u['tm'][ids]-u['tm'][ids-5]==25)
 idx=sample(a);start=len(idx);idx=idx[valid[idx].all(1)];ix=profile(idx,a)
 print('excluded for incomplete history',start-len(idx))
 cal=a[idx[:,1],3]==1;te=~cal;g=a[idx[:,1],0];gt=g[ix]
 print('cal, late, trials',[(len(y),len(set(y))) for y in (g[cal],g[te],gt)])
 time=a[idx[ix],4]-a[idx[ix,1],4][:,None]
 assert np.all(time[:,3]<=-1440)
 C,L=calc(T,idx);models={'raw':C}
 for k in ['pre','shortOnly','rand1','rand2','rand3']:
  y=common_model(k,ids);y[~valid]=np.nan
  models[k]=C-(y[idx[:,:2]][:,None,:,None]-y[idx[:,2:]][:,:,None,None])
 out=[];resp=[];diff=[];check=[];rates={}
 for b,u in [('local',{'raw':L}),('common',models)]:
  for k,y in u.items():
   q=confirm(y)
   def cut(v):return np.quantile(v[cal],.95,method='higher')
   w=np.array([cut(abs(q[:,l]).max(1)) for l in [0,1]])
   z=cut((abs(q)/w[None,:,None]).max((1,2)))
   rules={'short':np.array([w[0],np.inf]),'long':np.array([np.inf,w[1]]),'both':w*z}
   quiet={}
   for rule,lim in rules.items():
    alarms=(abs(q)>lim[None,:,None]).any((1,2))
    quiet[rule]=~alarms[ix]
    out.append([b,k,rule,*np.where(np.isfinite(lim),lim,0),cal.sum(),len(set(g[cal])),te.sum(),len(set(g[te])),alarms[cal].mean(),alarms[te].mean(),by(alarms[te],g[te]).mean(),len(ix),len(set(gt)),by(alarms[ix],gt).mean()])
   for tag,span in [('step',120),('ramp6',360),('ramp24',1440),('existing',0)]:
    dt=time[:,:,None]+np.arange(-29,1)
    if not span:profile0=np.ones(time.shape)
    elif tag=='step':profile0=(dt>=-span).mean(-1)
    else:profile0=np.clip(1+dt/span,0,1).mean(-1)
    delta=profile0[:,:2][:,None,:]-profile0[:,2:][:,:,None]
    for amp in [2,4,8]:
     hit={r:[] for r in rules}
     for t in range(y.shape[-1]):
      for sign in [-1,1]:
       if b=='common':v=y[ix]+sign*amp*delta[...,None]
       else:
        vals=T[idx[ix,:2]][:,None,:,:]-T[idx[ix,2:]][:,:,None,:]
        vals[...,t]+=sign*amp*delta
        v=loc(vals)
       if tag=='existing':assert np.max(abs(v-y[ix]))<1e-8
       trial=confirm(v)
       for r,l in rules.items():
        above=trial*sign>l[None,:,None];below=trial*sign< -l[None,:,None]
        ok=quiet[r]&above[:,:,t].any(1)&(above.any(1).sum(1)==1)&~below.any((1,2))
        hit[r].append(ok)
     for r,l in hit.items():
      value=np.mean(l,0);group=by(value,gt)
      rates[b,k,r,tag,amp]=group
      resp.append([b,k,r,tag,amp,len(gt),len(group),group.mean(),value.mean()])
 for (b,k,r,t,amp),v in rates.items():
  if b=='common' and k=='pre':
   for ref in ['raw','shortOnly','random']:
    other=rates[b,ref,r,t,amp] if ref!='random' else np.mean([rates[b,'rand'+str(i),r,t,amp] for i in (1,2,3)],0)
    d=v-other;ci=np.quantile(np.random.default_rng(2020).choice(d,(5000,len(d))).mean(1),[.025,.975])
    diff.append([r,t,amp,ref,len(d),sum(d>0),v.mean(),other.mean(),d.mean(),*ci])
 write('dual_background',out,'branch method rule cut_short cut_long calibration cal_segments late segments cal_rate pooled background trials trial_segments trial_background')
 write('dual_response',resp,'branch method rule path amplitude trials segments success pooled')
 write('dual_diff',diff,'rule path amplitude reference segments wins pre base delta low high')
 cache('trials',idx=idx,ix=ix)
 print('COMPLETE')
if __name__=='__main__':main()

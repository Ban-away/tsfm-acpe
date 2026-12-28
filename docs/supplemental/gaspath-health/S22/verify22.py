from combine22 import *
def main():
 lockfile=lock('validate')
 audit=[];results=[];pairs=[];ph=[]
 for h in (32,96):
  ids,w,z,y,g,f=get(h)
  a=dict(np.load(R/('all%d.npz'%h)));assert np.array_equal(a.pop('ids'),ids)
  t=tb.time.values[ids].astype('datetime64[s]').astype(int)
  assert np.min(np.diff(t))>=64+h
  # Verify segment assignment in the minute mask using actual event seconds.
  m=pd.read_pickle('runs/sec_v4/minmask.pkl')
  time=tb.time.values[ids,None]+np.arange(-64,h)*np.timedelta64(1,'s')
  idx=m.index.get_indexer(time.ravel().astype('datetime64[m]').astype('datetime64[ns]'))
  assert (idx>=0).all()
  match=(m.segment.values[idx].reshape(time.shape)==g[:,None]).all(1)
  valid=m.usable.values[idx].reshape(time.shape).all(1)
  print('mask',h,match.sum(),valid.sum(),len(ids))
  X=features(w,z);checks=[]
  for key in ['copies','fast','slow','wide','near','ordered']:
   q=np.load(R/(key+'0.npz'));ix=np.searchsorted(q['ids'],ids)
   assert np.array_equal(q['ids'][ix],ids)
   xp=q['values'][ix,:h//16].astype(float);assert np.isfinite(xp).all()
   if key=='ordered':
    checks.append(abs(xp-a['full0']).max())
    continue
   extra,c=stats(X,y,g,f,xp)
   a[key]=fork(extra,a['physics'],xp)
  for flag,tag in [(f==2,'late'),((f==2)&match&valid,'full_mask'),(f==1,'cal')]:
   assert sum(flag)>0
   data={}
   for k in ['multi_full0','multi_power0','multi_swap0','physics','copies','fast','slow','wide','near']:
    err=meanby(losses(y[flag],a[k][flag]),g[flag])
    data[k]=err
    results.append([h,tag,k,sum(flag),len(err),*err.mean(0)])
   for k,err in data.items():
    if k=='multi_full0':continue
    for i,metric in enumerate(groups[2:],2):
     pairs.append([h,tag,k,metric,*ci(data['multi_full0'][:,i],err[:,i])])
  # Independent raw probe reconstruction; confirm per-event and segment weights.
  test=f==2
  yt=w[:,64:,-8:].reshape(len(w),-1,16,8).mean(2)-w[:,56:64,-8:].mean(1,keepdims=True)
  chk=abs(yt-unpack(y)[:,:,3:]).max()
  v=a['multi_full0'];q=abs(yt-v[:,:,2:3]-v[:,:,3:]).mean((1,2))
  mae=np.mean([q[g==k].mean() for k in np.unique(g[test])])
  target=pd.read_csv(D/'combined.csv').query("part=='late' and seconds==@h and model=='multi_full0'").probe.iloc[0]
  assert abs(mae-target)<1e-7 and chk<1e-8
  audit.append([h,len(ids),len(np.unique(time)),sum(~match),sum(~valid),checks[0],chk,abs(mae-target)])
  for tag,flag in [('fit',f==0),('late',f==2)]:
   # Same-sign persistence over 3 seconds, within each event instead of segment medians
   vals=z[flag,64:,:3]*np.sign(tb.step.values[ids[flag]])[:,None,None]
   end=np.median(vals[:,-5:],axis=1);ok=(end>0).all(1)
   cross=vals>=end[:,None]*.5;u=cross[:,:-2]&cross[:,1:-1]&cross[:,2:]
   keep=ok&u.any(1).all(1);pt=u[keep].argmax(1);lag=pt[:,2]-pt[:,0]
   ph.append([h,tag,sum(flag),sum(keep),sum(lag>0),*np.quantile(lag,[.25,.5,.75])])
 write('validation',audit,'seconds events distinct_seconds segment_mismatch unusable order_max reconstruction_error mae_error')
 write('scales',results,'seconds set model events segments shaft pressure mean local probe')
 write('scales_paired',pairs,'seconds set comparator target segments improved estimate reference delta low high')
 write('events',ph,'seconds period events retained later q25 median q75')
if __name__=='__main__':main()

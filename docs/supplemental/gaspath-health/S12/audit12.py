from monitor12 import *
import json
# Reconcile raw cached extracts with included intervals.
m=pd.read_pickle(v4/'minmask.pkl')
ex=set(tb.seg)
for ff in ['runs/sec_v2/events.csv','runs/sec_v3/external_minutes.csv','runs/sec_v3/confirm_minutes.csv','runs/sec_v4/earlier.csv']:
 ex.update(pd.read_csv(ff).segment)
for _,z in pd.read_csv('reports/minute_v2/ramp_events.csv',parse_dates=['start','end']).iterrows():
 ex.update(m.loc[z.start-pd.Timedelta('8min'):z.end+pd.Timedelta('16min'),'segment'])
b=m[m.usable&~m.segment.isin(ex)].sort_index()
buf=np.vstack([np.load(f)['buf'] for f in R.glob('part_*.npz')])
ix=pd.to_datetime(buf[:,0].astype('int64'),unit='ms')+pd.Timedelta(hours=8)
assert ix.is_unique
z=pd.DataFrame(buf[:,1:],index=ix)
out=[];xx=[];gg=[];tt=[]
for group,a0 in b.groupby('segment'):
 tt0=a0.index
 chunks=np.split(np.arange(len(tt0)),np.flatnonzero(np.diff(tt0)!=np.timedelta64(1,'m'))+1)
 chunk=max(chunks,key=len)
 n=min(4,len(chunk)//5)
 for j in range(n):
  u=tt0[chunk[int((j+.5)*len(chunk)/n)-2]]
  secs=pd.date_range(u+pd.Timedelta(seconds=22),periods=256,freq='s')
  d=z.reindex(secs).values
  if not secs.isin(ix).all():tag='time_gap'
  elif not np.isfinite(d).all():tag='nonfinite'
  elif d[:,1].min()<1200 or d[:,4].min()<10000 or d[:,9].min()<7000:tag='operating'
  else:
   tag='kept'
   xx.append(d);gg.append(group);tt.append(u)
  out.append([tag])
j=np.argsort(tt)
assert np.array_equal(np.stack(xx)[j],w)
assert np.array_equal(np.array(gg)[j],g)
assert np.array_equal(np.array(tt,dtype='datetime64[s]')[j],t)
p=pd.DataFrame(out,columns=['reason']).value_counts().rename('windows').reset_index()
print('filter',p.to_string(index=False));p.to_csv(D/'filter.csv',index=False)
assert not set(g)&ex
a=np.load(R/'pred.npz');stats=pd.read_csv(D/'errors.csv').query("subset=='late'")
errs=[]
for key in a.files:
 v=abs(y[te]-a[key][te]).mean((1,2))
 errs.append(abs(pd.Series(v).groupby(g[te]).mean().mean()-stats[stats.method==key].probe.item()))
assert max(errs)<1e-7
# Independent rescore from perturbed absolute temperatures.
mon=pd.read_csv(D/'monitor.csv')
check=[]
for key in ['mean128','0_raw','0_full','0_isolated']:
 pred=a[key];r=y-pred
 loc,sc,p,cut=reference(r,'median')
 for name,pairs in [('one',np.eye(8)),('two',np.stack([np.isin(np.arange(8),zz) for zz in combinations(range(8),2)])),('common',np.ones((1,8)))]:
  scores=[]
  for vec in pairs:
   for direction in [-1,1]:
    u=temp[te,128:]+np.arange(1,129)[None,:,None]*vec[None,None,:]*direction/128
    d=agg(u)-anchor[te]-pred[te]
    b=np.median(d,axis=2,keepdims=True)
    z=(np.concatenate([b,d-b],axis=2)-loc)/sc
    cells=np.where(z>cut,1,np.where(z< -cut,-1,0))
    target=np.r_[direction,np.zeros(8)] if name=='common' else np.r_[0,vec.astype(float)*direction]
    hits=(cells[:,1:]==cells[:,:-1])&(cells[:,1:]!=0)
    ok=(hits.any(1)==(target!=0)).all(1)&(~hits|(cells[:,1:]==target)).all((1,2))&(p[te]<=cut)
    scores.append(pd.Series(ok).groupby(g[te]).mean().mean())
  value=mon[(mon.method==key)&(mon.center=='median')&(mon.kind==name)&(mon.amplitude==1)].exact_new.item()
  check.append(abs(value-np.mean(scores)))
assert max(check)<1e-7
print('verified',len(errs),max(errs),len(check),max(check))
diag=[]
for label,b in [('fit',tr),('cal',ca),('late',te)]:
 e=y[b]
 common,local=parts(e)
 share=(common**2).mean((1,2))/((e**2).mean((1,2))+1e-12)
 diag.append([label,len(e),np.median(share),np.median(np.ptp(w[b,:,1],1)),sum(abs(w[b,:,0]-w[b,:,1]).mean(1)>100)])
pd.DataFrame(diag,columns='period n median_common_energy median_power_range command_mismatch'.split()).to_csv(D/'physics.csv',index=False,float_format='%.8f')
print(diag)
print('COMPLETE')

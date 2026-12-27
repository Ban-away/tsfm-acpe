from data11 import *
from review10 import crit
a=np.load(R/'hold.npz')
assert len(np.unique(a['time']))==len(a['pre'])
sig=hashlib.sha256(a['pre'].tobytes()+(D/'native11.py').read_bytes()).hexdigest()
for j in range(4):
 f=np.load(R/f'native{j}.npz')
 assert f['sig'].item()==sig and np.array_equal(f['ids'],np.arange(len(a['time'])))
 assert np.isfinite(f['group']).all() and np.isfinite(f['uni']).all()
errs=[];check=[];prior=[]
def avg(v,g):return pd.Series(v).groupby(g).mean().mean()
for h in (32,96):
 ids,X,Y,g,masks=view(h)
 m=pd.read_pickle(v4/'minmask.pkl')
 ts=tb.time.values[ids].astype('datetime64[s]')[:,None]+np.arange(-64,h+1)*np.timedelta64(1,'s')
 mm=m.reindex(ts.flatten().astype('datetime64[m]'))
 assert mm.usable.all() and (mm.segment.values.reshape(ts.shape)==g[:,None]).all()
 for kind in ['hold','step','adaptive']:
  f=np.load(R/({'hold':'control','step':'step','adaptive':'adapt'}[kind]+str(h)+'.npz'))
  ss=f['ss']
  if kind=='hold':
   k=a['i'+str(h)]
   y=a['y'+str(h)][:,ss,2]
   t=a['time'][k];run=a['run'][k];q=split(t,run)[2]
   z=a['pre'][k]
   assert np.max(np.ptp(z[:,-16:,0],axis=1))<=1
   assert np.max(abs(z[:,:,-8:].mean(2)-z[:,:,9]))<1e-5
   assert not np.isin(t,tb.time.values.astype('datetime64[s]')).any()
   e=pd.read_csv(D/'few.csv')
   fl=f['group0'][:,ss==8]*(1-np.exp(-(ss+4.5)/16))/(1-np.exp(-12.5/16))
   err=abs(fl-y).mean(1)
   o=e.query("seconds==@h and budget==0 and prior=='group0_sat'")['mean'].item()
   errs.append(abs(avg(err[q],run[q])-o))
   recent=np.ptp(z[:,:,0],axis=1)
   for label,flag in [('all',q),('separated',q&thin(t,h)),('recent',q&(recent>=60)),('flat',q&(recent<=1))]:
    for v in [8,16,32]:
     for k1 in [4,8,16]:
      shape=1-np.exp(-(ss+4.5)/v)
      b=f['group0'][:,ss==k1]*shape/(1-np.exp(-(k1+4.5)/v))
      l=(z[:,-4:,9].mean(1)-z[:,-8:,9].mean(1))[:,None]*shape/(1-np.exp(-2/v))
      prior.append([h,label,v,k1,flag.sum(),len(set(run[flag])),avg(abs(b-y).mean(1)[flag],run[flag]),avg(abs(l-y).mean(1)[flag],run[flag])])
  else:
   assert np.array_equal(ids,f['ids'])
   t=ts[:,64];run=g;q=masks[2];y=Y[:,ss,2]
  p=thin(t,h)
  assert np.all(np.diff(t[p].astype('datetime64[s]').astype(int))>64+h)
  e=pd.read_csv(D/('adapt.csv' if kind=='adaptive' else 'scores.csv'))
  e=e.query("seconds==@h and subset=='late'") if kind=='adaptive' else e.query("task==@kind and h==@h and subset=='all'")
  assert set(e.method)==set(f.files)-{'ss','ids'}
  for _,row in e.iterrows():
   v=abs(f[row.method][q]-y[q]).mean(1)
   errs.append(abs(avg(v,run[q])-row.mae))
  check.append([h,kind,len(e),q.sum(),len(set(run[q])),p[q].sum()])
 prev=pd.read_csv(Path('reports/s10_codex/extra_shape.csv'))
 new=pd.read_csv(D/'monitor.csv')
 for key,method in [('strong','combined_history_0'),('S10_added','combined_history_0_group0')]:
  left=prev.query("seconds==@h and model==@method and rule=='orthogonal'").set_index('scenario')
  right=new.query("seconds==@h and method==@key").set_index('scenario')
  for col in ['background','added','auc']:
   err=(left.loc[right.index,col]-right[col]).abs().max()
   assert err<1e-7,(h,key,col,err)
assert max(errs)<1e-8
print('checks',len(errs),max(errs),check)
pd.DataFrame(prior,columns='seconds subset tau anchor windows runs group last4'.split()).to_csv(D/'saturation.csv',index=False,float_format='%.9f')
pd.DataFrame(check,columns='seconds task methods late runs separated'.split()).to_csv(D/'audit.csv',index=False)

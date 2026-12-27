from range13 import *
def prior(folder):
 if folder=='S12':
  z=np.load('runs/s12_codex/panel.npz')
  u=z['fold']==2
  v=z['w'][u]
  out={k:np.load(f'runs/s12_codex/native0_{k}.npz')['out'][u] for k in ['isolated','full','raw']}
  return v,z['g'][u],out
 from data10 import raw
 z=np.load('runs/s11_codex/hold.npz')
 i=z['i96'];i=i[z['time'][i].astype('datetime64[Y]').astype(int)>=54]
 ix=np.searchsorted(z['i96'],i)
 tim=tb.time.values.astype('datetime64[s]')[:,None]+np.arange(-256,161)*np.timedelta64(1,'s')
 k=np.isfinite(raw).all(2)
 uu,idx=np.unique(tim[k],return_index=True)
 pos=np.searchsorted(uu,z['time'][i])
 sl=pos[:,None]+np.arange(-64,96)
 assert (np.diff(uu[sl],axis=1)==np.timedelta64(1,'s')).all()
 h=raw[k][idx][sl]
 v=np.concatenate([h[:,:,:6],h[:,:,6:7],h[:,:,6:9],h[:,:,11:]],2)
 out={k:np.load(f'runs/s12_codex/challenge0_{k}.npz')['out'][ix] for k in ['isolated','full','raw']}
 return v,z['run'][i],out
def run():
 p=dict(np.load(R/'all.npz'))
 rows=[];sens=[];dataset=[]
 keys={'switch':['isolated','full'],'mix':['isolated','full','hold','raw']}
 route_map={k:route(p,sub)[1] for k,sub in keys.items()}
 for subset in ['S13','S12','S11']:
  if subset=='S13':
   v=w[te];b=g[te];pred={k:p[k][te] for k in ['isolated','full','raw','hold','dynamic','simple','self','uni','mean128']}
   target=y[te]
  else:
   v,b,out=prior(subset)
   pred={k:val.astype(float).reshape(len(v),-1,16,8).mean(2) for k,val in out.items()}
   L=128 if subset=='S12' else 64
   target=(v[:,L:,10:]-v[:,L-8:L,10:].mean(1,keepdims=True)).reshape(len(b),-1,16,8).mean(2)
   pred['hold']=np.zeros_like(target)
  L=64 if subset=='S11' else 128
  conds=inputs(v[:,:L])
  for factor in [.75,1,1.25]:
   code=phase(conds,factor)[:,-1]
   for k,order in route_map.items():pred[k]=np.stack([pred[i] for i in order])[code,np.arange(len(b))]
   for k,pr in pred.items():
    c,l=split(target-pr)
    vals=[avg(abs(e).mean((1,2)),b) for e in [target-pr,c,l]]
    sens.append([subset,factor,k,*vals])
    if factor!=1:continue
    for ref in ['isolated','full','hold']:
     d=by((abs(target-pr)-abs(target-pred[ref])).mean((1,2)),b)
     ci=np.quantile(np.random.default_rng(42).choice(d,(5000,len(d))).mean(1),[.025,.975])
     rows.append([subset,k,ref,len(b),len(d),sum(d<0),*vals,d.mean(),*ci])
   if factor==1:
    dataset.append([subset,len(b),len(set(b)),len(set(b)&set(g[tr|ca])),*np.bincount(code,minlength=3)])
 for fn,rec,cols in [('transfer',rows,'dataset method reference windows runs better probe common local delta low high'),('router',sens,'dataset factor method probe common local'),('overlap',dataset,'dataset windows runs shared_fit_cal low recent active')]:
  a=pd.DataFrame(rec,columns=cols.split())
  a.to_csv(D/(fn+'.csv'),index=False,float_format='%.8f')
  if fn=='transfer':print(a.query("method in ('switch','mix')").round(4).to_string(index=False))
  if fn=='overlap':print(a.to_string(index=False))
if __name__=='__main__':run()

"""Post hoc control. No refit of a neural model. Never pool thresholds across horizons."""
from combine22 import *
from monitor22 import vec,score,quantile,correction,scenarios
for h in (32,96):
 ids,w,z,y,g,f=get(h);k=h//16;tr=f==0;c=f==1;b=f==2
 old=np.load(R/('all%d.npz'%h));assert np.array_equal(old['ids'],ids)
 src=np.load(R/'triple0.npz');ix=np.searchsorted(src['ids'],ids)
 assert np.array_equal(src['ids'][ix],ids)
 v=src['values'][ix,:k].astype(float)
 extra,_=stats(features(w,z),y,g,f,v)
 enhanced=fork(extra,old['physics'],v);base=old['multi_power0']
 prior=np.ptp(w[:,:64,0],1)>1
 P=correction(k,.2)
 tab=pd.read_csv(D/'attention_monitor.csv')
 reference=meanby(losses(y[b],enhanced[b])[:,-1],g[b])
 for name,sel in [('triple',np.ones(len(y),bool)),('multi_power0',np.zeros(len(y),bool)),('history',prior),('reverse',~prior)]:
  pred=np.where(sel[:,None,None],enhanced,base)
  err=meanby(losses(y[b],pred[b])[:,-1],g[b]);delta=err-reference
  lo,hi=np.quantile(np.random.default_rng(907).choice(delta,(5000,len(delta))).mean(1),[.025,.975])
  e=np.delete(unpack(y)-unpack(pred),2,axis=2)
  r=P@e;v0=vec(r)
  mu=np.median(v0[tr],0);sd=np.maximum(1.4826*np.median(abs(v0[tr]-mu),axis=0),[.1,.01]+[.01]*9)
  s=score((v0-mu)/sd);ref=np.ones(11)
  for sl in [slice(0,2),slice(2,3),slice(3,11)]:ref[sl]=quantile(abs(s[c,:,sl]).max((1,2)),g[c],.90)
  hit=abs(s/ref).max((1,2));cut=quantile(hit[c],g[c],.95)
  alarms=[]
  for kind,cat,amp,offset,t in scenarios(k):
   if amp!=2 or cat!='common':continue
   q=score((vec(r[None,b]+(P@offset)[:,None])-mu)/sd)/ref
   want=t[:,None,:];match=(q*want[:,:,None,:]>cut).any(2)
   exact=(match|(want==0)).all(2)&(hit[b]<=cut)&~((abs(q)>cut)&(q*want[:,:,None,:]<=0)).any((2,3))
   val=meanby(exact.mean(0),g[b]).mean()
   alarms.append(val)
   if name in ('triple','multi_power0'):
    check=tab[(tab.seconds==h)&(tab.model==name)&(tab['shape']==kind)&(tab.target==cat)].iloc[0]
    assert abs(val-check.exact)<1e-7 and abs(meanby(hit[b]>cut,g[b]).mean()-check.late)<1e-7
  print(h,name,*[f'{x:.7f}' for x in [err.mean(),delta.mean(),lo,hi,meanby(hit[c]>cut,g[c]).mean(),meanby(hit[b]>cut,g[b]).mean(),*alarms]])

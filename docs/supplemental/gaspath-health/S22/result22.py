from combine22 import *
from monitor22 import vec,score,quantile,correction,scenarios
def analyze():
 guard=lock('result')
 matches=[];scores=[];pairs=[];monitor=[]
 for h in (32,96):
  ids,w,z,y,g,f=get(h);k=h//16;tr=f==0;c=f==1;b=f==2
  a=dict(np.load(R/('all%d.npz'%h)));assert np.array_equal(a.pop('ids'),ids)
  X=features(w,z)
  other=['triple','double','strong','adaptive','patch','opposite']
  for key in ['copies']+other:
   q=np.load(R/(key+'0.npz'));ix=np.searchsorted(q['ids'],ids)
   assert np.array_equal(q['ids'][ix],ids)
   xp=q['values'][ix,:k].astype(float);assert np.isfinite(xp).all()
   if key=='copies':copies=xp;continue
   if key=='triple':
    dif=abs(xp-copies)
    matches.append([h,*dif.max((0,1))[:3],dif[:,:,3:].max(),dif.mean()])
    assert dif.max()<.002
   extra,reg=stats(X,y,g,f,xp)
   a[key]=fork(extra,a['physics'],xp)
  for flag,tag in [(b,'late'),(c,'cal'),(b&(tb.step.values[ids]>0),'up'),(b&(tb.step.values[ids]<0),'down')]:
   data={}
   for name in ['multi_full0','multi_power0','physics']+other:
    err=meanby(losses(y[flag],a[name][flag]),g[flag])
    data[name]=err
    scores.append([h,tag,name,sum(flag),len(err),*err.mean(0)])
   for m in ['triple','adaptive','patch','strong']:
    for name,err in data.items():
     if m!=name:
      for i,label in enumerate(groups[2:],2):
       pairs.append([h,tag,m,name,label,*ci(data[m][:,i],err[:,i])])
  for m in ['multi_full0','multi_power0','physics']+other:
   e=np.delete(unpack(y)-unpack(a[m]),2,axis=2)
   P=correction(k,.2)
   r=P@e;v=vec(r)
   mu=np.median(v[tr],0);sd=np.maximum(1.4826*np.median(abs(v[tr]-mu),axis=0),[.1,.01]+[.01]*9)
   s=score((v-mu)/sd)
   # Equal global budget with 90th percentile family scales
   ref=np.ones(11)
   for sl in [slice(0,2),slice(2,3),slice(3,11)]:
    ref[sl]=quantile(abs(s[c,:,sl]).max((1,2)),g[c],.90)
   hit=abs(s/ref).max((1,2));cut=quantile(hit[c],g[c],.95)
   for kind,cat,amp,offset,t in scenarios(k):
    if amp!=2:continue
    q=score((vec(r[None,b]+(P@offset)[:,None])-mu)/sd)/ref
    want=t[:,None,:]
    match=(q*want[:,:,None,:]>cut).any(2)
    exact=(match|(want==0)).all(2)&(hit[b]<=cut)&~((abs(q)>cut)&(q*want[:,:,None,:]<=0)).any((2,3))
    monitor.append([h,m,kind,cat,meanby(hit[c]>cut,g[c]).mean(),meanby(hit[b]>cut,g[b]).mean(),meanby(exact.mean(0),g[b]).mean()])
 write('equivalence',matches,'seconds shaft pressure common local mean_error')
 write('attention',scores,'seconds set model events segments shaft pressure mean local probe')
 write('attention_pairs',pairs,'seconds set model baseline target segments better estimate reference delta low high')
 write('attention_monitor',monitor,'seconds model shape target calibration late exact')
if __name__=='__main__':analyze()

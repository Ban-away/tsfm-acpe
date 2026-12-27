from data11 import *
from itertools import combinations
rows=[];comp=[]
for h in (32,96):
 src=np.load(R/'hold.npz');i=src['i'+str(h)]
 t=src['time'][i];g=src['run'][i];w=src['pre'][i];tr,ca,te=split(t,g)
 f=np.load(R/f'control{h}.npz');ss=f['ss']
 y=src['y'+str(h)][:,ss,2]
 x=history(w)[:,:,:3];d=x-x[:,-8:].mean(1,keepdims=True)
 u=d.reshape(len(d),-1)
 shape=1-np.exp(-(ss+4.5)/16)
 priors={'zero':f['constant'],'decay':f['decay'],'native':f['group0']}
 for key in ['group0','uni0','group1','group2','group3']:
  priors[key+'_sat']=f[key][:,ss==8]*shape[None]/(1-np.exp(-12.5/16))
 priors['last4_sat']=d[:,-4:,2].mean(1,keepdims=True)*shape[None]/(1-np.exp(-2/16))
 # One identical fixed-capacity update per prior. No calibration records used.
 names=list(priors);A=np.stack(list(priors.values()),2)
 ids=np.unique(g[tr]);assert len(ids)==12
 for budget in [0,1,3,12]:
  choices=list(combinations(ids,budget))
  if len(choices)>36:
   choices=[choices[j] for j in np.random.default_rng(42).choice(len(choices),36,replace=False)]
  errors=[]
  for selected in choices:
   idx=tr&np.isin(g,selected)
   assert not (idx&(te|ca)).any()
   if budget==0:pred=A[te]
   else:
    sub=u[idx];q=np.clip((u-sub.mean(0))/sub.std(0).clip(1e-6),-10,10)/np.sqrt(u.shape[1])
    q=np.c_[q,np.ones(len(q))]
    _,iv,c=np.unique(g[idx],return_inverse=True,return_counts=True)
    b=q[idx].T/(c[iv]*budget)
    weight=np.linalg.solve(b@q[idx]+.01*np.eye(q.shape[1]),b@(y[idx,:,None]-A[idx]).reshape(idx.sum(),-1))
    pred=A[te]+(q[te]@weight).reshape(A[te].shape)
   errors.append(meanby(abs(pred-y[te,:,None]).mean(1),g[te]))
  errors=np.stack(errors)
  for j,key in enumerate(names):
   e=errors[:,:,j];v=e.mean(1)
   rows.append([h,budget,key,len(choices),e.mean(),np.median(v),v.min(),v.max()])
   for ref in ['zero','decay','last4_sat','uni0_sat']:
    delta=e-errors[:,:,names.index(ref)]
    a=delta.mean(0)
    ci=np.quantile(np.random.default_rng(907).choice(a,(5000,len(a))).mean(1),[.025,.975])
    comp.append([h,budget,key,ref,len(a),sum(a<0),a.mean(),*ci])
p=pd.DataFrame(rows,columns='seconds budget prior combinations mean median minimum maximum'.split())
p.to_csv(D/'few.csv',index=False,float_format='%.9f')
pd.DataFrame(comp,columns='seconds budget prior reference runs better delta low high'.split()).to_csv(D/'few_pairs.csv',index=False,float_format='%.9f')
print(p.pivot(index=['seconds','budget'],columns='prior',values='mean').round(5).to_string())

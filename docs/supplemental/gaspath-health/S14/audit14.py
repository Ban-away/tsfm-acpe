from data14 import *
from monitor13 import attacks,threshold
w,y,c,l,f,s,g=load()
a=np.load(R/'joint.npz');b=np.load(R/'shared_joint.npz')
z=np.load('runs/s13_codex/joint.npz')
assert np.allclose(a['obs'],y)
for k in ['level','ctr','den','common','local']:
 np.testing.assert_allclose(a['frozen_'+k],z['full_full_'+k],atol=1e-6)
 np.testing.assert_allclose(b['frozen_'+k],a['frozen_'+k],atol=1e-7)
rows=[];matches={};pairs=[];err=[]
for name in ['power','frozen','lora','gru','tcn','sgru','stcn']:
 extra=name in ['sgru','stcn']
 src=b if extra else a
 ref=pd.read_csv(D/('shared_joint.csv' if extra else 'joint.csv'))
 def get(k):return src[name+'_'+k]
 c0,l0,ctr,scale,cut=map(get,['common','local','ctr','den','level'])
 for k in [2,3,4]:
  ix=f==k;run=g[ix]
  def extrema(u):
   ce=np.median(u-c0[ix],axis=-1,keepdims=True)
   le=u-l0[ix]
   r=(np.concatenate([ce,le-np.median(le,axis=-1,keepdims=True)],-1)-ctr)/scale[ix]/cut[ix,None,:]
   return np.minimum(r[...,1:,:],r[...,:-1,:]).max(-2),np.minimum(-r[...,1:,:],-r[...,:-1,:]).max(-2)
  u,v=extrema(y[ix])
  score=np.maximum(u,v).max(-1)
  for kind,ds,labels in attacks():
   pos,neg=extrema(y[None,ix]+ds[:,None,None,:]*(np.arange(1,129).reshape(8,16).mean(1)[None,None,:,None]/128))
   for q in [0,.025,.05,.10]:
    factor=threshold(score,run,1-q) if q else 1.
    bg=score>factor
    exact=((pos>factor)==(labels[:,None,:]>0)).all(2)&((neg>factor)==(labels[:,None,:]<0)).all(2)&~bg
    rate=pd.Series(exact.mean(0)).groupby(run).mean().values
    matches[name,k,kind,q]=rate
    rows.append([name,k,kind,q,avg(bg.astype(float),run),rate.mean()])
    if not q:
     row=ref[(ref.method==name)&(ref.period==k)&(ref.kind==kind)&(ref.amp==1)]
     err.append(abs(rate.mean()-row.exact_new.item()))
     err.append(abs(bg.sum()-row['count'].item()))
for (name,k,kind,q),value in matches.items():
 d=value-matches['frozen',k,kind,q]
 pairs.append([name,k,kind,q,d.mean(),*np.quantile(np.random.default_rng(42).choice(d,(5000,len(d))).mean(1),[.025,.975])])
assert max(err)<1e-7
print('verified',len(err),max(err))
p=pd.DataFrame(rows,columns='model period kind nominal_bg background exact'.split())
p.to_csv(D/'diagnostic.csv',index=False,float_format='%.8f')
pd.DataFrame(pairs,columns='model period kind nominal_bg delta low high'.split()).to_csv(D/'diagnostic_pairs.csv',index=False,float_format='%.8f')
print(p.query("nominal_bg==.05").pivot(index=['model','period','background'],columns='kind',values='exact').round(4).to_string())
print('COMPLETE')

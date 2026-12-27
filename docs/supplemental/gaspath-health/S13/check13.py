from score13 import *
a0=np.load('runs/s12_codex/panel.npz')
keep=(a0['fold']==2)&~np.isin(a0['g'],G[F<2])
temp=np.vstack([T,a0['w'][keep,:,10:]])
src=np.load(R/'joint.npz')
f=src['period'];groups=src['b']
obs=temp[:,128:].reshape(len(f),8,16,8).mean(2)-temp[:,120:128].mean(1,keepdims=True)
assert np.allclose(obs,src['obs'])
joint=pd.read_csv(D/'joint.csv')
check=[];rows=[];details={};comparisons=[]
for k in ['plain_hist','full_full','plain_power','plain_pressure','plain_full','live_live']:
 level=src[k+'_level'];mu=src[k+'_ctr'];scale=src[k+'_den']
 for stage in [2,3,4]:
  m=f==stage;run=groups[m]
  def daily(v):
   ce=np.median(v-src[k+'_common'][m],axis=-1,keepdims=True)
   le=v-src[k+'_local'][m]
   x=(np.concatenate([ce,le-np.median(le,axis=-1,keepdims=True)],-1)-mu)/scale[m]/level[m,None,:]
   return np.minimum(x[...,:-1,:],x[...,1:,:]).max(-2),np.minimum(-x[...,:-1,:],-x[...,1:,:]).max(-2)
  u,v=daily(obs[m])
  p=np.maximum(u,v).max(-1)
  for kind,dims,truth in attacks():
   x=obs[None,m]+dims[:,None,None,:]*(np.arange(1,129).reshape(8,16).mean(1)[None,None,:,None]/128)
   pos,neg=daily(x)
   for rate in [0,.025,.05,.10]:
    # Evaluation-only ROC diagnostic. Never use these multipliers as deployment thresholds.
    h=1. if not rate else threshold(p,run,1-rate)
    bg=p>h
    hit=((pos>h)==(truth[:,None,:]>0)).all(2)&((neg>h)==(truth[:,None,:]<0)).all(2)&~bg
    exact=pd.Series(hit.mean(0)).groupby(run).mean().values
    if not rate:
     sel=joint[(joint.method==k)&(joint.period==stage)&(joint.kind==kind)&(joint['shape']=='ramp')&(joint.amp==1)]
     check.extend([abs(exact.mean()-sel.exact_new.item()),abs(bg.sum()-sel['count'].item())])
    details[k,stage,kind,rate]=exact
    rows.append([k,stage,kind,rate,avg(bg.astype(float),run),exact.mean()])
for (k,i,j,q),val in details.items():
 if k!='full_full':continue
 for ref in ['plain_power','plain_hist','live_live']:
  diff=val-details[ref,i,j,q]
  comparisons.append([k,ref,i,j,q,diff.mean(),*np.quantile(np.random.default_rng(42).choice(diff,(5000,len(diff))).mean(1),[.025,.975])])
assert max(check)<1e-7
print('verified',len(check),max(check))
p=pd.DataFrame(rows,columns='method period kind requested_bg background exact_new'.split())
p.to_csv(D/'roc.csv',index=False,float_format='%.8f')
pd.DataFrame(comparisons,columns='method ref period kind requested_bg delta low high'.split()).to_csv(D/'roc_pairs.csv',index=False,float_format='%.8f')
print(p.query("requested_bg==.05").pivot(index=['method','period','background'],columns='kind',values='exact_new').round(4).to_string())
print('COMPLETE')

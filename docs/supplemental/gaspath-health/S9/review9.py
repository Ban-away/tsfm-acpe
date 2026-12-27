from common9 import *
import torch
torch.set_num_threads(1)
kinds=['pre','rand1','rand2','rand3','raw']
def get(g,stage,k,sd):
 if g=='old' and k in ('pre','rand1','raw'):
  label=dict(pre='pre_last',rand1='rand_last',raw='raw')[k]
  f=prev/f'few_{label}_{sd}.npz'
 else:f=R/(key((g,stage,k,sd))+'.npz')
 z=np.load(f)
 assert np.array_equal(z['idx'],ev)
 v=z['pred']
 assert v.shape==(len(ev),11) and np.isfinite(v).all() and abs(v[:,3:].sum(1)).max()<1.e-3
 return v.astype('d')
def report():
 jobs0=list(jobs());assert len(list(R.glob('*.npz')))==len(list(R.glob('*.pt')))==len(jobs0)
 for t in jobs0:
  name=key(t)
  z=torch.load(R/(name+'.pt'),map_location='cpu',weights_only=True)
  assert z['job']==name and z['sig']==np.load(R/(name+'.npz'))['sig'].item()
  assert all(torch.isfinite(b).all() for b in z['net'].values())
 out=[];compare=[];seeds=[]
 for g in groups:
  for stage in ['short','direct']:
   if (g,stage) in [('old','direct'),('all','short')]:continue
   P={k:np.stack([get(g,stage,k,sd) for sd in [42,123,789]]) for k in kinds}
   for w in ([1] if stage=='short' else ws):
    for phase,m in [('cal',cal),('late',te)]:
     j=I[m] if stage=='short' else I[m&(age>=w)]
     u=np.searchsorted(ev,j)
     if stage=='direct':assert np.array_equal(ev[u-w],j-w)
     Y=y[q[j]]-y[q[j]-5*w];b=s[j]
     _,ix,cnt=np.unique(b,return_inverse=True,return_counts=True)
     def reduce(z):
      a=np.column_stack([z[:,:3],z[:,3:].mean(1)])
      return np.column_stack([np.bincount(ix,weights=col)/cnt for col in a.T])
     scores={}
     for k in kinds+['zero']:
      if k=='zero':z=Y[None]
      elif stage=='short':z=Y-P[k][:,u]
      else:z=Y-(P[k][:,u]-P[k][:,u-w])
      scores[k]=reduce(abs(z).mean(0))
      out.append([g,stage,w*5,phase,k,len(j),len(cnt),*scores[k].mean(0),*reduce(abs(z.mean(0))).mean(0)])
      if k!='zero' and phase=='late':
       for sd,v in zip([42,123,789],z):seeds.append([g,w*5,k,sd,*reduce(abs(v)).mean(0)])
     scores['randMean']=np.mean([scores[k] for k in kinds if k.startswith('rand')],0)
     for k in ['randMean','raw','zero']:
      for idx,name in enumerate(['common','speed','pressure','local']):
       d=(scores['pre']-scores[k])[:,idx]
       compare.append([g,w*5,phase,k,name,len(d),d.mean(),*ci(d),sum(d<0)])
 for name,t,cols in [('scores',out,'cohort stage minutes phase model points segments common speed pressure local avg_common avg_speed avg_pressure avg_local'),('paired',compare,'cohort minutes phase other target runs diff lo hi wins'),('seeds',seeds,'cohort minutes model seed common speed pressure local')]:
  pd.DataFrame(t,columns=cols.split()).to_csv(D/(name+'.csv'),index=False,float_format='%.9f')
 print('verified',len(jobs0),len(out),len(compare))
if __name__=='__main__':report()

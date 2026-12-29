"""Independent arithmetic audit of the locked S47 contrasts. No model fitting or inference."""
from common47 import D,R,lock,sample,seeds,write,assert_ready,np,pd

def main():
 assert_ready()
 hold=lock('intervals')
 original=pd.read_csv(D/'contrast.csv',float_precision='round_trip')
 rows=[]
 for clock in ('original','other'):
  x=sample(clock)
  g=x['g']
  hi=(np.ptp(x['x'][:,312:,0].astype(float),axis=1)>x['cut'])
  assert np.array_equal(hi,x['active'])
  use=(x['p']==2)
  blocks=[('all','risk1',use,6),('active','risk',use&hi,30),('all','risk',use,30)]
  checks={}
  def add(name,arr):
   # Separate channel sums and direct indexing by segment, no columns() or weights_for().
   e=(abs(arr[:,:,0])/20+abs(arr[:,:,1])/5+abs(arr[:,:,2]))/3
   for sub,metric,idx,h in blocks:
    checks[name,sub,metric]=np.array([e[idx&(g==key),:h].mean() for key in sorted(set(g[idx]))])
  with np.load(R/('base_'+clock+'.npz')) as b:
   ref=b['driver']
   for name in b.files:add(name,b[name])
   for tag in ['last','tail']:
    with np.load(R/('head_'+tag+'.npz')) as a:add(tag,ref-a[clock])
   for family in ['tcn','gru','rand']:
    avg=np.zeros_like(ref,dtype=float)
    for s in seeds:
     name=family+str(s)
     if name=='rand42':v=b[name]
     else:
      with np.load(R/('head_'+name+'.npz')) as a:v=ref-a[clock]
      add(name,v)
     avg+=v
    add(family+'_ensemble',avg/3.)
    for sub,m,_,_ in blocks:
     checks[family+'_mean',sub,m]=np.mean([checks[family+str(s),sub,m] for s in seeds],axis=0)
  for sub,m,idx,h in blocks:
   y=checks['parallel_pre',sub,m];n=len(y)
   pairs=original[(original['sample']==clock)&(original.phase=='late')&(original.subset==sub)&(original.metric==m)]
   assert len(pairs)==pairs.control.nunique()==23
   take=np.random.default_rng(4601).integers(n,size=(5000,n))
   largest=0.
   for z in pairs.itertuples(index=False):
    v=checks[z.control,sub,m]
    diff=y-v
    assert n==z.groups and (diff<0).sum()==z.lower
    bounds=np.percentile(diff[take].mean(1),[2.5,97.5])
    ab=np.array([y.mean()-z.candidate,v.mean()-z.baseline,diff.mean()-z.delta,
                 1-y.mean()/v.mean()-z.relative_reduction,*(bounds-np.array([z.lo,z.hi]))])
    largest=max(largest,abs(ab).max())
   assert largest<1.e-8
   rows.append([clock,sub,m,idx.sum(),n,len(pairs),largest])
 write('intervals',rows,'sample subset metric windows groups comparisons max_error')
 print('paired bootstrap audit',sum(t[-2] for t in rows),'maximum difference',max(t[-1] for t in rows))
if __name__=='__main__':main()

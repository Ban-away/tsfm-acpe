"""Within the same original matched background, decompose lost confirmations in temporal order."""
from margin34 import *
def main():
 h=lock('parts')
 ac.slow33.write=ac.check_existing
 x,G,g,a,p,j,models,Q,use,threshold,ng,t0=ac.slow33.prepare()
 starts,at,inc=ac.windows(x,G,g,a,p,j,models,ng,t0,34)
 test=p[starts]==2
 v=models['matched'][3][at]
 b=abs(ac.slow33.sign(np.stack([v[:,:-1],v[:,1:]],2))).max(1)
 c=ac.slow33.wq(b[~test],ac.slow33.wt(g[starts[~test]]),.9)
 z=v[test];q=b[test]<=c;gp=g[starts[test]]
 m=inc['matched'];base=np.ones_like(m);base[:,0]=0
 def delta(lag):
  t=np.arange(-1,34)[None,:,None]*65+np.arange(64)+.5-65*lag
  return np.broadcast_to(np.clip(t/1440,0,1).mean(2),m.shape)
 f=delta(0);recent=sum(delta(i) for i in range(4))/4
 assert (base>=f).all() and (f>=recent-1.e-10).all() and (recent>=m-1e-10).all()
 records=[];source=pd.read_csv(D/'margin.csv')
 for amp in [.5,1.,2.]:
  result=[]
  for gain in [base,f,recent,m]:
   pair=[q&(amp>minimum(sign*z,gain,c)) for sign in [-1,1]]
   result.append(np.mean(pair,0))
  res=by(np.column_stack(result),gp)
  amount=-np.diff(res,axis=1);assert amount.min()>-1.e-9
  target=source[(source.method=='matched')&(source.amplitude==amp)].iloc[0]
  assert abs(amount.sum(1).mean()-target.limited)<1e-8 and abs(res.mean(0)[-1]-target.success)<1e-8
  records.append([amp,*res.mean(0),*amount.mean(0)])
 write('parts',records,'amp full ramp recent matched formation averaging reference')
if __name__=='__main__':main()

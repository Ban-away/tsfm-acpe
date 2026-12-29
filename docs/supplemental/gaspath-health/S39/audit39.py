"""Alternate weighted normal equations and per-segment replay, order statistic check."""
from cross39 import np,pd,D,write
def main():
 a=np.load('runs/s38_codex/sample.npz')
 g=a['g'];p=a['p'];y=a['Y'];z=a['Z']/[1000.,10.,1.]-[5,2.5,100]
 v=a['guide'][:,-30:].mean(1)
 i,j=np.triu_indices(3);x=np.c_[z,z[:,i]*z[:,j]]
 train=np.unique(g[p==0]);eligible=np.unique(g[p>0])
 group=np.unique(g);assert len(group)==75
 def coefs(X,Y):
  A=0;B=0
  for k in train:
   mask=g==k
   w=X[mask]-X[mask].mean(0)
   A=A+w.T@w/len(w);B=B+w.T@(Y[mask]-Y[mask].mean(0))/len(w)
  return np.linalg.solve(A,B)
 est=x@coefs(x,y)
 slope=coefs(np.c_[x,y[:,1]],v)[-1]
 assert abs(slope-pd.read_csv(D/'association.csv').slope.iloc[0])<1.e-9
 rows=[];basis=pd.read_csv(D/'budget.csv');cross=pd.read_csv(D/'cross.csv')
 base=cross.query('estimate=="plain" and limits=="plain" and amplitude==20').iloc[0]
 # Independent reference thresholds taken from the frozen S38 result.
 lim0=pd.read_csv('reports/s38_codex/shaft.csv').iloc[0]
 nominal=lim0[['limit_T','limit_N','limit_P']].values.astype(float)
 assert abs(base.bound-nominal[1])<1.e-7
 for name,vv in [('none',None),('now',v),('previous',a['guide'][:,4:34].mean(1))]:
  def phi(s):return np.c_[x,s,s*s,s[:,None]*z]
  if vv is not None:coef=coefs(phi(vv),y[:,1])
  def predictor(offset):
   out=est.copy()
   if vv is not None:out[:,1]=phi(vv+offset)@coef
   return out
  raw=y-predictor(0.)
  before={k:raw[g==group[np.searchsorted(group,k)-1]][-48:].mean(0) for k in eligible}
  def windows(val,k):return val[g==k][48:]-before[k]
  def score(X):
   b=np.where(X[1:]*X[:-1]>0,np.minimum(abs(X[1:]),abs(X[:-1])),0)
   return b
  U=[];wt=[]
  for k in np.unique(g[p==1]):
   b=score(windows(raw,k))
   t=b[:,1].copy();t[(b[:,0]>nominal[0])|(b[:,2]>nominal[2])]=np.inf
   U.extend(t);wt.extend([1/len(t)]*len(t))
  order=np.argsort(U);threshold=np.array(U)[order[np.searchsorted(np.cumsum(np.array(wt)[order]),.99*len(np.unique(g[p==1])))]]
  lim=nominal.copy();lim[1]=threshold
  bg={k:(score(windows(raw,k))>lim).any(1) for k in np.unique(g[p==2])}
  src=basis[(basis.model==name)&(basis.rule=='union')].iloc[0]
  assert abs(src.limit-threshold)<1.e-6 and src['count']==sum(sum(val) for val in bg.values())
  for fac in [0,1]:
   values=[];kept=[]
   for sign in [-1,1]:
    # Current segment only changes. Compute entire counterfactual, subtract original reference.
    change=y.copy();change[:,1]+=sign*20.
    new=change-predictor(sign*20.*slope*fac)
    for k,quiet in bg.items():
     h=windows(new,k)[:,1]
     side=sign*h>threshold
     assert len(side)==len(quiet)+1
     values.append(np.mean(side[:-1]&side[1:]&~quiet))
     kept.append(sign*np.mean((h-windows(raw,k)[:,1])[1:]))
   rate=np.mean(values);truth=src.linked if fac else src.added
   assert abs(rate-truth)<1e-8
   rows.append([name,fac,threshold,rate,abs(rate-truth),np.mean(kept)])
 write('audit',rows,'model linked limit rate error retained')
if __name__=='__main__':main()

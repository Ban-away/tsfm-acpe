"""Rebuild signal paths by a scalar recurrence. Recompute empirical thresholds using sorted ranks."""
from common45 import *
def audit():
 guard=lock('audit');d=data();p=d['p'];g=d['g'];paths=np.load(R/'path.npz')
 s=paths['off'];x=d['x'];w=np.load(O/'bench.npz')
 t=w['start'];b=w['truth'];u=np.unique(g[p==0])
 m=masks(d);c=m['cal']
 assert t[p==0].max()+416<=t[c].min() and t[c].max()+416<=t[p>=2].min()
 assert len(set(g[p==0])&set(g[c]))+len(set(g[p<2])&set(g[p>=2]))==0
 def apart(t1,t2):
  z=np.sort(t2);q=z.searchsorted(t1)
  return min(abs(t1-z[q.clip(0,len(z)-1)]).min(),abs(t1-z[(q-1).clip(0,len(z)-1)]).min())
 assert apart(t[m['disjoint']],t[m['late']])>=416
 assert np.array_equal(b.reshape(len(g),6,16,3).mean(2),np.load(O/'basis.npz')['Y'])
 assert np.all(x[:,320:,1:]==0) and len(set(t))==len(d['first'])
 assert np.array_equal(x[d['first']][d['inv']],x)
 ages=np.full(len(g),4);ages[p==0]=np.searchsorted(u,g[p==0])%4
 coeff=paths['B'][ages];knots=paths['K'][ages];point=d['c']
 z=x[:,:,0].astype(float)
 # Evaluate in original units, then re-center, without calling split45.
 a=coeff[:,0]+coeff[:,5]*(point[:,1,None]-20)/10+coeff[:,6]*(point[:,2,None]-100)/5
 tr=np.zeros_like(s,dtype=float)
 for j in range(4):
  piece=(z+point[:,0,None]-knots[:,j,None]).clip(0)
  for k in range(3):tr[:,:,k]+=piece*coeff[:,j+1,k,None]
 for k in range(3):tr[:,:,k]+=a[:,k,None]*z
 rho=np.exp(-1/6)
 for j in range(1,416):
  tr[:,j,2]=rho*tr[:,j-1,2]+(1-rho)*tr[:,j,2]
 tr-=tr[:,312:320].mean(1,keepdims=True)
 delta=abs(tr-s).max()
 assert delta<.0002
 write('path_check',[[len(t),len(set(t)),sum(m['disjoint']),sum(m['short']),delta]],'windows unique_windows disjoint short absmax')
 del tr,s,z,b
 g0=g[c]
 def quant(x):
  r=np.argsort(x,kind='stable');freq=np.unique(g0,return_inverse=True,return_counts=True)
  cum=np.cumsum(1./freq[2][freq[1]][r])/len(freq[0])
  return x[r[np.searchsorted(cum,.99)]]
 limits=pd.read_csv(D/'limits.csv').set_index(['method','replica'])
 Y=np.load(O/'basis.npz')['Y'][:,-2:]
 methods=dict(np.load(R/'readout.npz'));methods['linear44']=np.load(O/'linear.npz')['linear_specific'][:,-2:]
 P=np.load(R/'scores.npz');rows=[]
 for name in P.files:
  preds=[methods[name]] if name in methods else [np.load(O/(name[:-2]+'_'+str(k)+'.npz'))['pred'][:,-2:] for k in range(440,445)]
  res=[];err=0
  for k,pred in enumerate(preds):
   r=Y-pred
   z=np.where(np.sign(r[c,0])==np.sign(r[c,1]),np.minimum(abs(r[c,0]),abs(r[c,1])),0)
   L=np.array([quant(v) for v in z.T]);J=quant((z/L).max(1))
   ref=limits.loc[(name,k)].to_numpy()[:4]
   err=max(err,abs(np.r_[L,J]-ref).max())
   norm=r/L
   F=((norm[:,0]>J)&(norm[:,1]>J))|((norm[:,0]<-J)&(norm[:,1]<-J))
   quiet=~F.any(1);mae=abs(r[:,-1]);am=np.array([20.,5.,1.])
   data0=[(mae/am).mean(1),mae,~quiet,F]
   for q in (np.ones(96),np.arange(1,97)/96.):
    add=q.reshape(6,16).mean(1)[-2:,None]*am
    lo=((r-add)/L<-J).all(1);hi=((r+add)/L>J).all(1)
    data0.append((lo.astype(float)+hi)*.5*quiet[:,None])
   res.append(np.column_stack(data0))
  mismatch=abs(np.mean(res,0)-P[name]).max()
  assert max(err,mismatch)<1.e-8,(name,err,mismatch)
  rows.append([name,len(preds),len(Y),err,mismatch])
 write('check',rows,'method replicas windows max_bound_error max_score_error')
 print('OK',delta,len(rows),sum(x[1] for x in rows))
if __name__=='__main__':audit()

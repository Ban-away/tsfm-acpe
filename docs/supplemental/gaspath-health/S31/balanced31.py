from common31 import *
from recoverfit31 import layout
from fit31 import weight,ci
from scipy.linalg import eigh
def main():
 h=lock('balanced');d=dict(np.load(R/'short.npz'));g=d['group'];p=d['period'];a=d['a'];b=d['b'];y=d['y'];L=layout(d)
 old=np.load(R/'recfit.npz');alphas=np.logspace(-4,1,6)
 ids=np.flatnonzero(p[d['start']]==0)
 stops=g[L['next'][1]];stops=stops[p[L['next'][1]]==0]
 assert len(stops)==24
 split=np.split(ids,stops[[6,12,18]])
 masks=[np.isin(g,np.concatenate(split[:k])) for k in (1,2,3,4)]
 test=[np.isin(g,split[k]) for k in (1,2,3)]
 stats=[];errors=[];results={};cv=[];checks=[]
 def grid(x,mask):
  i=a[mask[b]];j=b[mask[b]];w=weight(g[j]);X=[]
  for t in x:
   r=t.astype(float);r=r-np.average(r[i],axis=0,weights=w)
   X.append(r/(np.sqrt(w@np.sum((r[j]-r[i])**2,axis=1))*np.sqrt(len(x))))
  X=np.column_stack(X);A=(X[j]-X[i])*np.sqrt(w)[:,None];q=(y[j]-y[i])*np.sqrt(w)
  dual=A.shape[0]<A.shape[1];T=A if dual else A.T
  val,U=eigh(T@T.T,driver='evd')
  proj=U.T@(q if dual else A.T@q)
  coef=U@(proj[:,None]/(val[:,None]+alphas))
  return X@(A.T@coef if dual else coef)
 for mode in ('stats3','load','paired_plain','paired_tangent','paired_value','paired_every','paired_reverse','paired_random1','paired_random2','paired_random3'):
  if mode=='stats3':
   x=d['X'][:,:,:3];parts=[x.mean(1),x.std(1),x[:,-16:].mean(1)-x[:,:16].mean(1)]
  else:
   name='sp_load' if mode=='load' else 'rec_'+mode[7:]
   parts=np.split(np.load(R/(name+'.npz'))['features'],2,axis=1)
  oof=[]
  for k,tr in enumerate(masks):
   Y=grid(parts,tr)
   if k<3:
    i,j=L['next'];ok=test[k][j];i=i[ok];j=j[ok]
    assert len(i)==6 and g[tr].max()<min(g[i])
    cv.append([mode,k+1,len(np.unique(g[tr])),len(j)])
    if len(j):oof.append(abs((y[j]-y[i])[:,None]-(Y[j]-Y[i])))
  err=abs(Y[:,2]-old[mode]).max();assert err<1.e-6,err
  loss=np.vstack(oof).mean(0);best=int(np.argmin(loss))
  checks.append([mode,err,np.vstack(oof).shape[0],alphas[best],loss[best],loss[2]])
  for case in ('next','stop','late','inside'):
   i,j=L[case]
   for tag,period in [('cal',1),('post',2)]:
    ok=p[j]==period;D=abs((y[j[ok]]-y[i[ok]])[:,None]-(Y[j[ok]]-Y[i[ok]]))
    r=by(D,g[j[ok]]);results[mode,case,tag]=r[:,best]
    for k,alph in enumerate(alphas):
     stats.append([mode,case,tag,len(r),alph,loss[k],int(k==best),r[:,k].mean()])
 for case in ('next','stop','late','inside'):
  for tag in ('cal','post'):
   for name in ('paired_plain','load','paired_value','paired_every','paired_reverse','stats3','paired_random1','paired_random2','paired_random3'):
    diff=results['paired_tangent',case,tag]-results[name,case,tag]
    errors.append([case,tag,name,len(diff),sum(diff<0),diff.mean(),*ci(diff)])
 write('balanced',stats,'method subset phase runs penalty validation chosen mae')
 write('balanced_folds',cv,'method fold train_runs validation_runs')
 write('balanced_check',checks,'method reproduction validation_runs selected best_validation original_validation')
 write('balanced_pair',errors,'subset phase control runs better delta low high')
 print('COMPLETE tuning')
if __name__=='__main__':main()

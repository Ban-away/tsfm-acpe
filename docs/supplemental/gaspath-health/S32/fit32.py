from base32 import *
alphas=10.**np.arange(-6,1)
def fit(X,Y,g,p):
 from scipy.linalg import eigh
 def learn(tr,te):
  x=X[tr].astype(float);z=X[te].astype(float);y=Y[tr]
  _,i,n=np.unique(g[tr],return_inverse=True,return_counts=True)
  w=1/n[i]/len(n)
  mu=w@x;my=w@y;x-=mu;z-=mu
  scale=np.sqrt(w@(x*x)).clip(1.e-6);scale=scale/np.sqrt(np.mean(scale**2))
  x/=scale;z/=scale
  A=x.T*w;gram=A@x;rhs=A@(y-my)
  vals,U=eigh(gram,driver='evd')
  coef=U@((U.T@rhs)[:,None]/(vals[:,None]+alphas*np.trace(gram)))
  return z@coef+my
 ids=np.unique(g[p==0]);assert len(ids)==28
 errs=[]
 for k in [14,21]:
  tr=np.isin(g,ids[:k]);te=np.isin(g,ids[k:k+7]);assert max(np.flatnonzero(tr))<min(np.flatnonzero(te))
  errs.append(by(abs(learn(tr,te)-Y[te,None]),g[te]))
 loss=np.vstack(errs).mean(0);j=loss.argmin()
 y=np.zeros(len(Y));y[p>0]=learn(p==0,p>0)[:,j]
 return y,j,loss
def predictors(d):
 x=d['x'].astype(float);n=len(x)
 b=x.reshape(n,20,8,4).mean(2);c=b[:,:,0:3].reshape(n,-1)
 z=np.column_stack([c,b[:,:8,3]])
 P=np.column_stack([b[:,:,0],b[:,:8,3]])
 return {'power':P,'joint':z,'speed':np.column_stack([P,b[:,:,1]]),'pressure':np.column_stack([P,b[:,:,2]])}
def evaluate(d,pred,pairs,name):
 p=d['p'];g=d['g'];y=d['y'];dp=d['dp']
 rows=[];diff=[]
 for phase in [1,2]:
  for label,pick in [('all',p==phase),('moving',(p==phase)&(abs(dp)>=60)),('quiet',(p==phase)&(abs(dp)<60)),('up',(p==phase)&(dp>=60)),('down',(p==phase)&(dp<=-60))]:
   gp=g[pick];er={}
   for m,v in pred.items():
    u=y-v;cut=np.quantile(abs(u[p==1]),.99,method='higher')
    e=u[pick];bg=abs(e)>cut
    metric=np.column_stack([abs(e),e,bg,*[(~bg)&(abs(e)+cut<a) for a in [.5,1.,2.]]])
    z=by(metric,gp);er[m]=z[:,0]
    rows.append([phase,label,m,sum(pick),len(z),cut,*z.mean(0)])
   for m,c in pairs:
    r=er[m]-er[c];diff.append([phase,label,m,c,len(r),sum(r<0),r.mean(),*ci(r)])
 write(name,rows,'phase subset method samples groups cut mae bias background both05 both1 both2')
 write(name+'_diff',diff,'phase subset method control groups wins delta low high')
def main():
 h=lock('fit');d=data();g=d['g'];p=d['p'];y=d['y']
 pred={k:d[k] for k in ['legacy','linear']};rows=[];pairs=[]
 def run(key,x):
  v,j,loss=fit(x,y,g,p);pred[key]=v;rows.extend([[key,a,loss[i],int(i==j)] for i,a in enumerate(alphas)])
  print(key,round(loss[j],5),flush=True)
 for key,z in predictors(d).items():run(key,z)
 for k in [0,1]:
  with np.load(R/f'op{k}.npz') as a:
   for model in ['sync','delay','bank','late']:
    for layer in [6,12]:
     key=model+str(layer)
     run(('r' if k else '')+key,a[key])
     if k==0:pairs.extend([(key,c) for c in ['legacy','joint','r'+key,'sync'+str(layer)] if c!=key])
 pairs.extend([('joint','legacy'),('joint','power'),('joint','speed'),('joint','pressure')])
 write('grid',rows,'method penalty validation chosen')
 save('pred',**pred)
 evaluate(d,pred,pairs,'score')
if __name__=='__main__':main()

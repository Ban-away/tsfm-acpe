from core33 import *
from robust32 import solve
def basis(x):
 u=x[:,:,0].astype(float).reshape(-1,20,8).mean(2)
 delta=np.diff(u,axis=1,prepend=u[:,:1])
 rails=np.stack([delta.clip(0),delta.clip(max=0)],2).cumsum(1)
 assert abs(rails.sum(2)-(u-u[:,:1])).max()<1.e-7
 V=[]
 for tau in [0,4,8,16,32]:
  q=np.exp(-8/tau) if tau else 0
  z=rails.copy()
  for k in range(1,20):z[:,k]=q*z[:,k-1]+(1-q)*rails[:,k]
  V.append(.016*(z[:,-2:].mean(1)-z[:,7]))
 V=np.stack(V,2)
 ctx,forced=coords(x.astype(float))
 B=np.column_stack([u,x[:,:64,3].astype(float).reshape(-1,8,8).mean(2),forced])
 assert np.allclose(V[:,:,0].sum(1),.016*(u[:,-2:].mean(1)-u[:,7]))
 return B,V
def covars(d):
 g=d['g'];p=d['p'];dp=d['dp'];y=d['y'];B,V=basis(d['x'])
 def pred(name):
  i=int(name)
  return np.vstack([np.load(S/f'thermal{i}.npz')['delta'][:,::2],np.load(S/f'confirm{i}.npz')['single']])
 return B,V,pred(0),pred(1)
def evaluate(d,pred,pairs,name):
 p=d['p'];g=d['g'];y=d['y'];dp=d['dp']
 rows=[];diff=[]
 for phase in np.unique(p[p>0]):
  for label,pick in [('all',p==phase),('moving',(p==phase)&(abs(dp)>=60)),('quiet',(p==phase)&(abs(dp)<60)),('up',(p==phase)&(dp>=60)),('down',(p==phase)&(dp<=-60))]:
   gp=g[pick];er={}
   if len(gp)==0:continue
   for m,v in pred.items():
    u=y-v;cut=np.quantile(abs(u[p==1]),.99,method='higher')
    e=u[pick];bg=abs(e)>cut
    metric=np.column_stack([abs(e),e,bg])
    z=by(metric,gp);er[m]=z[:,0]
    rows.append([phase,label,m,sum(pick),len(z),cut,*z.mean(0)])
   for m,c in pairs:
    r=er[m]-er[c];diff.append([phase,label,m,c,len(r),sum(r<0),r.mean(),*ci(r)])
 write(name,rows,'phase subset method samples groups cut mae bias background')
 write(name+'_diff',diff,'phase subset method control groups wins delta low high')
def main():
 h=lock('prepare');d=get();B,V,u,r=covars(d);p=d['p'];g=d['g'];y=d['y'];dp=d['dp'];old=np.load(S/'route.npz')
 pred={};stats=[]
 for method,X in [('filter',B),('prior',np.c_[B,u]),('random',np.c_[B,r])]:
  v=solve(X,y,g,dp,p==0,np.ones(len(y),bool),.0001,.15,1.e6)
  err=abs(v[(p==1)|(p==2)]-old['fixed'+method][p[:len(old['fixed'+method])]>0]).max()
  assert err<1.e-7,err
  pred[method]=v;stats.append([method,err])
 ids=np.unique(g[p==0]);rows=[];pairs=[]
 for name,z in [('pooled',V.sum(1)),('separate',V.reshape(len(g),-1)),('asym',V[:,0]-V[:,1])]:
  for key,aux in [('base',B),('pre',np.c_[B,u])]:
   X=np.c_[aux,z];label=name+'_'+key
   loss=[];grid=[1e-5,1e-4,1e-3,1e-2]
   for j in [14,21]:
    train=np.isin(g,ids[:j]);val=np.isin(g,ids[j:j+7])
    assert np.flatnonzero(train).max()<np.flatnonzero(val).min()
    out=np.column_stack([solve(X,y,g,dp,train,val,k,.15,1e6) for k in grid])
    loss.append(by(abs(out-y[val,None]),g[val]))
   loss=np.vstack(loss).mean(0);best=np.argmin(loss)
   rows.extend([[label,k,l,int(j==best)] for j,(k,l) in enumerate(zip(grid,loss))])
   pred[label]=solve(X,y,g,dp,p==0,np.ones(len(y),bool),grid[best],.15,1e6)
   pairs.extend([(label,c) for c in ['prior','filter']])
 write('base_check',stats,'method reconstruction')
 write('base_grid',rows,'method penalty validation chosen')
 save('design',B=B,V=V,u=u,r=r);save('pred',**pred)
 evaluate(d,pred,pairs,'linear')
 print('complete')
if __name__=='__main__':main()

from data23 import *
from fit22 import features,stats,losses,ci,smooth,unpack
from combine22 import fork
def groupwt(g):
 u,inv,c=np.unique(g,return_inverse=True,return_counts=True)
 return 1/c[inv]/len(u)
def history(w):
 a=w[:,:64];delta=np.diff(a[:,:,0],axis=1)
 ix=abs(delta)>1
 had=ix.any(1)
 age=np.where(had,ix[:,::-1].argmax(1)+1,64)
 net=a[:,63,0]-a[:,0,0]
 m=a[:,56:64].mean(1)
 z=m[:,9]-a[:,48:56,9].mean(1)
 return np.column_stack([had,age,net,z,m[:,0]-m[:,1],ix.sum(1)])
def dfeatures(w):
 n=len(w);k=(w.shape[1]-64)//16
 p=w[:,64:,1]-w[:,56:64,1].mean(1,keepdims=True)
 u=np.c_[np.zeros(n),p]
 F=np.stack([p]+[smooth(u,t)[:,1:] for t in (4,16,48)],2).reshape(n,k,16,4)
 x=F.mean(2)
 a=w[:,56:64].mean(1)
 r=np.stack([(a[:,1]-4000)/1000,(a[:,6]-20)/10,(a[:,7]-100)/5],1)
 return np.concatenate([x,F[:,:,-1]-F[:,:,0],x[:,:,:1]*r[:,None,:],abs(x[:,:,:1]),x[:,:,:1]*np.eye(k)[None,:,:]],2)
def ridge(X,y,g,f,zero=False,reg=None):
 n,k,d=X.shape
 def fit(b,e,alphas):
  w=np.repeat(groupwt(g[b]),k)/k
  u=X[b].reshape(-1,d);v=y[b].ravel()
  x0=0 if zero else w@u
  y0=0 if zero else w@v
  sd=np.sqrt(w@((u-x0)**2)).clip(1e-5)
  z=(u-x0)/sd
  xx=(z.T*w)@z;xy=(z.T*w)@(v-y0)
  return np.stack([((X[e]-x0)/sd)@np.linalg.solve(xx+la*np.eye(d),xy)+y0 for la in alphas])
 tr=f==0
 if reg is None:
  grid=[.0001,.001,.01,.1,1.,10.]
  loss=[]
  for s in np.unique(g[tr]):
   b=g==s
   loss.append(abs(fit(tr&~b,b,grid)-y[b]).mean((1,2)))
  reg=grid[np.argmin(np.mean(loss,0))]
 return fit(tr,f>=0,[reg])[0],reg
def setup(a,idx,h):
 w=a['w'][idx,:64+h];g=a['g'][idx];f=a['f'][idx]
 z=channels(w);z-=z[:,56:64].mean(1,keepdims=True)
 y=z[:,64:].reshape(len(w),-1,16,11).mean(2)
 X=features(w,z)
 return w,g,f,y,X
def load(a,key,idx,h):
 q=np.load(R/(key+'.npz'));assert np.array_equal(q['t'],a['t'])
 v=q['values'][idx,:h//16].astype(float);assert np.isfinite(v).all()
 return v
def extended(w,X):
 a=history(w)
 k=X[0].shape[1]
 b=np.repeat(a[:,None,:],k,1)
 return np.concatenate([X[0],b,b[:,:,[2,3]]*np.arange(1,k+1)[None,:,None],dfeatures(w)],2)
def estimate(a,h,stream=False,prelim=False):
 ix=select(a,h,stream);w,g,f,y,X=setup(a,ix,h)
 k=h//16;tr=f==0;z=history(w);prior=z[:,0]==1
 assert np.all(np.diff(a['t'][ix])>=64+h)
 t=a['t'][ix];yy=y[:,:,2];phys,_=stats(X,y,g,f)
 params=[]
 def read(name,x,shift=0.,zero=False,reg=None):
  ans,la=ridge(x,yy-shift,g,f,zero,reg)
  params.append([h,int(stream),name,la])
  return ans+shift
 p={'physics':phys,'hold':np.zeros_like(y)}
 v=load(a,'triple',ix,h);base=phys.copy()
 def attach(name,m,local=v):
  pred=base.copy();pred[:,:,2]=m
  p[name]=fork(pred,phys,local)
 def actual(name,z):
  return read(name,np.concatenate([X[0],z[:,:,2:3]],2))
 attach('triple',actual('triple',v))
 extra=extended(w,X)
 attach('physical_plus',read('physical_plus',extra))
 attach('triple_plus',read('triple_plus',np.concatenate([extra,v[:,:,2:3]],2)))
 if prelim:
  errors=[]
  for name in ['physics','triple','physical_plus','triple_plus']:
   for tag,flag in [('prior',prior),('quiet',~prior)]:
    mask=flag&(f==2)
    s=np.sign(w[mask,67,0]-w[mask,63,0])[:,None]
    e=(yy[mask]-p[name][mask,:,2])*s
    for j in range(k):
     q=meanby(e[:,j],g[mask])
     errors.append([h,name,tag,j+1,len(q),q.mean(),*ci(q,np.zeros_like(q))[-2:],meanby(abs(e[:,j]),g[mask]).mean()])
  write('resid'+str(h),errors,'seconds model stratum block segments along low high mae')
  return
 for name in ('power','patch','history','high'):
  u=load(a,name,ix,h)
  attach(name,actual(name,u),u)
 # beta_history in {1,3,5} per pre-history stratum; beta_current=3
 opts=[load(a,name,ix,h) for name in ['patch','triple','high']]
 candidates=[]
 for i in range(3):
  for j in range(3):
   u=np.where(prior[:,None,None],opts[j],opts[i])
   x=np.concatenate([X[0],u[:,:,2:3]],2)
   val=[]
   for s in np.unique(g[tr]):
    b=g==s
    v0,_=ridge(x,yy,g,np.where(tr&~b,0,1),reg=.01)
    val.append(abs(v0[b]-yy[b]).mean())
   candidates.append([np.mean(val),i,j])
 _,i,j=min(candidates)
 params.extend([[h,int(stream),'beta_quiet',[1,3,5][i]],[h,int(stream),'beta_prior',[1,3,5][j]]])
 u=np.where(prior[:,None,None],opts[j],opts[i])
 attach('gated',actual('gated',u),u)
 c=np.load(R/'continuation.npz');assert np.array_equal(c['t'],a['t'])
 corr=c['ridge'][ix,:k];decay=c['decay'][ix,:k]
 flat=load(a,'flat',ix,h);dx=v[:,:,2]-flat[:,:,2]
 assert abs(flat[:,:,2]+dx-v[:,:,2]).max()<1e-8
 simple=dfeatures(w)
 shadow=w.copy();shadow[:,64:,1]=shadow[:,56:64,1].mean(1,keepdims=True)
 assert abs(dfeatures(shadow)).max()<1e-8
 dual=np.concatenate([simple,dx[:,:,None]],2)
 for tag,C,Z in [('C_only',corr,None),('C_physical',corr,simple),('C_delta',corr,dx[:,:,None]),('C_joint',corr,dual),('decay_joint',decay,dual),('flat_joint',flat[:,:,2],dual),('zero_joint',0.,dual)]:
  attach(tag,C if Z is None else read(tag,Z,C,True,.01))
 # Replace the hold path with a different training history independent of the evaluation set.
 rng=np.random.default_rng(202623)
 pool=np.flatnonzero(tr)
 other=np.array([rng.choice(pool[g[pool]!=s]) for s in g])
 wrong=v[:,:,2]-flat[other,:,2]
 arr=np.concatenate([simple,wrong[:,:,None]],2)
 attach('wrong_ref',read('wrong_ref',arr,corr,True,.01))
 for key,terms in [('both',[v[:,:,2],flat[:,:,2]]),('with_C',[v[:,:,2],corr]),('all_paths',[v[:,:,2],flat[:,:,2],corr]),('wrong_both',[v[:,:,2],flat[other,:,2]])]:
  attach(key,read(key,np.concatenate([X[0],np.stack(terms,2)],2)))
 # Standalone all-physical estimation uses its own local readout instead of Chronos local estimates.
 p['physical_only']=fork(p['physical_plus'],phys,phys)
 label=('stream' if stream else 'main')+str(h)
 atomic(R/(label+'.npz'),idx=ix,**p)
 return p,params
def main():
 guard=lock('fit');a=arrays();rows=[];reg=[]
 for h in (32,96):
  for stream in (False,True):
   preds,settings=estimate(a,h,stream);reg+=settings
   ix=select(a,h,stream);w,g,f,y,X=setup(a,ix,h)
   prior=history(w)[:,0]==1
   for name,v in preds.items():
    for label,b in [('all',f==2),('prior',(f==2)&prior),('quiet',(f==2)&~prior)]:
     rows.append([h,int(stream),name,label,*meanby(losses(y[b],v[b]),g[b]).mean(0)])
   print(h,stream)
 write('fit',rows,'seconds stream model cohort shaft pressure mean local probe')
 write('parameters',reg,'seconds stream model value')
 print('COMPLETE')
if __name__=='__main__':main()

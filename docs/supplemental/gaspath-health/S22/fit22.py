from base22 import *
groups=['shaft','press','mean','local','probe']
def unpack(y):
 return np.concatenate([y[:,:,:3],y[:,:,3:]+y[:,:,2:3]],2)
def split(v):
 return np.stack([v[:,:,0],v[:,:,1],v[:,:,2],v[:,:,3:].mean(2)],2)
def losses(y,v):
 return np.concatenate([split(abs(y-v)),abs(unpack(y)[:,:,3:]-unpack(v)[:,:,3:]).mean(2,keepdims=True)],2).mean(1)
def ci(a,b):
 d=a-b;idx=np.random.default_rng(202622).integers(len(d),size=(5000,len(d)))
 return [len(a),sum(d<0),a.mean(),b.mean(),d.mean(),*np.quantile(d[idx].mean(1),[.025,.975])]
def features(w,z):
 p=w[:,:,1]
 s=[p,smooth(p,4),smooth(p,16)]
 r=np.stack(s,2);r-=r[:,56:64].mean(1,keepdims=True)
 u=r[:,64:].reshape(len(w),-1,16,3);v=u.mean(2)
 a=p[:,56:64].mean(1)
 b=w[:,56:64,6].mean(1)
 base=np.stack([a,b,w[:,56:64,7].mean(1)],1)
 step=w[:,67,0]-w[:,63,0]
 H=v.shape[1];t=np.tile(np.eye(H),(len(w),1,1))
 def copy(x):return np.repeat(x[:,None],H,axis=1)
 level=v[:,:,:1]
 common=np.concatenate([t,copy(base),v,u[:,:,-1]-u[:,:,0],copy(step[:,None])*t,level*copy(base),abs(level),copy(z[:,40:56,:3].mean(1)),copy(z[:,:40,:3].mean(1))],2)
 local=np.concatenate([common,copy(z[:,40:56,3:].mean(1))],2)
 return common,local
def stats(X,Y,g,f,extra=None):
 n,h,d=Y.shape;out=np.empty_like(Y);alphas=[.0001,.001,.01,.1,1,10];choices=[]
 for k in range(4):
  col=[k] if k<3 else list(range(3,11))
  x=X[int(k==3)]
  if extra is not None:x=np.concatenate([x,extra[:,:,col]],2)
  u=x.reshape(n*h,-1);t=Y[:,:,col].reshape(n*h,-1);s=np.repeat(g,h)
  def solve(train,ev):
   a=np.repeat(train,h);b=np.repeat(ev,h)
   _,inv,cnt=np.unique(s[a],return_counts=True,return_inverse=True)
   wt=1/cnt[inv]/len(cnt)
   m=wt@u[a];sd=np.maximum(np.sqrt(wt@((u[a]-m)**2)),1e-6);r=(u[a]-m)/sd
   mu=wt@t[a];xx=(r.T*wt)@r;xy=(r.T*wt)@(t[a]-mu)
   coef=np.linalg.solve(xx+np.array(alphas)[:,None,None]*np.eye(len(xx)),np.broadcast_to(xy,(len(alphas),*xy.shape)))
   return ((u[b]-m)/sd@coef+mu).reshape(len(alphas),sum(ev),h,len(col))
  tr=f==0;cv=[]
  for seg in np.unique(g[tr]):
   q=g==seg;cv.append(abs(solve(tr&~q,q)-Y[q][:,:,col]).mean((1,2,3)))
  idx=np.mean(cv,0).argmin();choices.append(alphas[idx])
  out[:,:,col]=solve(tr,f>=0)[idx]
 out[:,:,3:]-=out[:,:,3:].mean(2,keepdims=True)
 return out,choices
def main():
 guard=lock('fit');scores=[];pairs=[];params=[];checks=[]
 for h in (32,96):
  ids,w,z,y,g,f=get(h)
  X=features(w,z)
  check=w.copy();check[:,64:,4:]+=1
  assert all(np.array_equal(a,b) for a,b in zip(X,features(check,channels(check)-channels(check)[:,56:64].mean(1,keepdims=True))))
  for j in range(1,h//16):
   b=w.copy();b[:,64+j*16:,:]+=100
   assert all(np.array_equal(a[:,:j],v[:,:j]) for a,v in zip(X,features(b,z)))
  base,c=stats(X,y,g,f);params.append([h,'physics',*c])
  outputs={'physics':base,'hold':np.zeros_like(y)}
  for key in ['power0','full0','split0','reverse0','role0','role1','role2','role3']:
   a=np.load(R/(key+'.npz'));ix=np.searchsorted(a['ids'],ids)
   assert np.array_equal(a['ids'][ix],ids)
   v=a['values'][ix,:h//16].astype(float)
   assert np.isfinite(v).all()
   outputs[key]=v;outputs['joint_'+key],c=stats(X,y,g,f,v);params.append([h,key,*c])
  for prefix in ('','joint_'):outputs[prefix+'random']=np.mean([outputs[prefix+'role'+str(i)] for i in (1,2,3)],0)
  assert all(abs(q[:,:,3:].sum(2)).max()<1e-4 for q in outputs.values())
  atomic(R/('pred%d.npz'%h),ids=ids,**outputs)
  for tag,a in [('cal',f==1),('late',f==2),('up',(f==2)&(tb.step.values[ids]>0)),('down',(f==2)&(tb.step.values[ids]<0))]:
   vals={}
   for k,v in outputs.items():
    loss=meanby(losses(y[a],v[a]),g[a]);vals[k]=loss
    scores.append([h,tag,k,sum(a),len(loss),*loss.mean(0)])
   for k in ['role0','joint_role0']:
    for b,x in vals.items():
     if k!=b:
      for i,m in enumerate(groups):pairs.append([h,tag,k,b,m,*ci(vals[k][:,i],x[:,i])])
  print('done',h)
 write('estimation',scores,'seconds part model events segments shaft pressure mean local probe')
 write('paired',pairs,'seconds part model baseline target segments better estimate reference delta low high')
 write('ridge',params,'seconds feature shaft pressure mean local')
if __name__=='__main__':main()

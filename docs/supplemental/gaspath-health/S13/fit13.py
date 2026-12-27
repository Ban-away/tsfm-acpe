from phase13 import *
a=np.load(R/'panel.npz');g=a['g'];t=a['t'];w=a['w'];tr,ca,te=[a['fold']==i for i in range(3)]
x=inputs(w[:,:128]);s=phase(x)[:,-1];labels=['low','recent','active']
def by(v,b):return np.stack([v[b==k].mean(0) for k in np.unique(b)])
def avg(v,b):return by(v,b).mean(0)
def weights(b):
 _,i,n=np.unique(b,return_inverse=True,return_counts=True)
 p=1/n[i];return p/p.sum()
def agg(u):return u.reshape(len(u),8,16,-1).mean(2)
def split(v):
 c=v.mean(2,keepdims=True)
 return c,v-c
temp=w[:,:,10:];anchor=temp[:,120:128].mean(1,keepdims=True)
y=agg(temp[:,128:]-anchor)
def ridge(z,b,alpha=.01):
 # z: N, K, channels. Only earlier segments fit the coefficients.
 m=z[tr].reshape(-1,z.shape[-1]);u=(z-m.mean(0))/m.std(0).clip(1e-6)
 u=u.clip(-8,8)/np.sqrt(u.shape[-1])
 u=np.concatenate([np.ones_like(u[:,:,:1]),u],2)
 v=u[tr].reshape(-1,u.shape[-1])
 h=v.T*np.repeat(weights(g[tr])/z.shape[1],z.shape[1])
 coeff=np.linalg.solve(h@v+alpha*np.eye(h.shape[0]),h@b[tr].reshape(len(v),-1))
 return (u@coeff).reshape(b.shape)
def history():
 c,l=split(y)
 z=x.reshape(len(x),16,8,12).mean(2)
 z=z-z[:,-1:]
 def fold(a,b):return ridge(a.reshape(len(a),1,-1),b)
 return fold(z[:,:,:4],c)+fold(z[:,:,4:],l)
def cond(v):
 # All mechanical inputs at a bin are observed by that bin's endpoint.
 z=inputs(v)[:,:,:3]
 z=np.concatenate([z,v[:,:,6:8].mean(2,keepdims=True)],2)
 mean=z[:,120:128].mean(1,keepdims=True)
 u=z.reshape(len(z),16,16,4).mean(2)
 a=[u[:,8-j:16-j]-mean for j in [0,1,2,4,8]]
 for tau in [8,32,64]:
  q=z.copy();alpha=np.exp(-1/tau)
  for j in range(1,len(q[0])):q[:,j]=alpha*q[:,j-1]+(1-alpha)*q[:,j]
  a.append(agg(q[:,128:])-q[:,120:128].mean(1,keepdims=True))
 return np.concatenate(a,2)
def predictions():
 p={k:agg(np.load(R/(k+'.npz'))['out'].astype(float)) for k in ['dynamic','terminal','reverse','isolated','self','full','raw','uni','random1','random2']}
 p['hold']=np.zeros_like(y)
 p['mean128']=np.broadcast_to(temp[:,:128].mean(1,keepdims=True)-anchor,y.shape)
 p['history']=history()
 f=cond(w);mean,local=split(y)
 c=ridge(f,mean)
 for key in ['mean128','hold','dynamic','isolated','uni','raw','history']:
  p['cond_'+key]=c+split(p[key])[1]
 for key in ['dynamic','isolated','full','raw','uni','history']:
  forecast=split(p[key])[0]
  p['correct_'+key]=forecast+ridge(f,mean-forecast)+split(p['mean128'])[1]
 # Innovation in the measured mechanical response, jointly read with forecasts.
 p['cond_joint']=ridge(np.concatenate([f,split(p['dynamic'])[0]],2),mean)+split(p['mean128'])[1]
 return p
def review(p):
 rows=[];pairs=[]
 masks={'all':te,'cal':ca,**{k:te&(s==i) for i,k in enumerate(labels)}}
 for subset,m in masks.items():
  stats={}
  for k,v in p.items():
   r=y[m]-v[m];c,l=split(r)
   a=by(np.stack([abs(i).mean((1,2)) for i in [r,c,l]],1),g[m])
   stats[k]=a
   rows.append([subset,k,m.sum(),len(a),*a.mean(0)])
  for ref in ['isolated','dynamic','cond_mean128']:
   for k,v in stats.items():
    d=v-stats[ref];n=len(d)
    ci=np.quantile(d[np.random.default_rng(1337).integers(n,size=(3000,n))].mean(1),[.025,.975],axis=0)
    for j,key in enumerate(['probe','common','local']):
     pairs.append([subset,k,ref,key,n,sum(d[:,j]<0),d[:,j].mean(),*ci[:,j]])
 pd.DataFrame(pairs,columns='subset method reference metric runs better delta low high'.split()).to_csv(D/'pairs.csv',index=False,float_format='%.8f')
 z=pd.DataFrame(rows,columns='subset method windows runs probe common local'.split());z.to_csv(D/'forecast.csv',index=False,float_format='%.8f')
 print(z.query("subset=='all'").round(4).to_string(index=False))
if __name__=='__main__':
 p=predictions();review(p)
 atomic(R/'pred.npz',**p)

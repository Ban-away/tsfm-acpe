from native12 import *
a=np.load(R/'panel.npz')
w=a['w'];g=a['g'];t=a['t'];tr,ca,te=[a['fold']==i for i in range(3)]
def by(v,b):return np.stack([v[b==k].mean(0) for k in np.unique(b)])
def avg(v,b):return by(v,b).mean(0)
def weights(b):
 _,i,n=np.unique(b,return_inverse=True,return_counts=True)
 p=1/n[i];return p/p.sum()
def ridge(x,y,offset):
 # Each forecast bin and probe receives its own weights.
 x=x.reshape(len(x),-1)
 x=np.clip((x-x[tr].mean(0))/x[tr].std(0).clip(1e-6),-10,10)/np.sqrt(x.shape[1])
 x=np.c_[x,np.ones(len(x))]
 b=x[tr].T*weights(g[tr]);z=(y-offset)[tr].reshape(tr.sum(),-1)
 gain=b@z
 return offset+(x@np.linalg.solve(b@x[tr]+.01*np.eye(len(b)),gain)).reshape(y.shape)
def agg(x):return x.reshape(len(x),8,16,8).mean(2)
temp=w[:,:,10:];anchor=temp[:,120:128].mean(1,keepdims=True)
y=agg(temp[:,128:]-anchor)
def parts(v):
 mean=v.mean(2,keepdims=True)
 return mean,v-mean
def models():
 x=inputs(w[:,:128]);x=x-x[:,-8:].mean(1,keepdims=True)
 short=x.reshape(len(x),16,8,12).mean(2)
 pred={'persistence':np.zeros_like(y)}
 for k in (32,128):
  pred['mean'+str(k)]=np.broadcast_to(temp[:,128-k:128].mean(1,keepdims=True)-anchor,y.shape)
 pred['ridge']=ridge(short,y,0)
 pred['ridge_raw']=ridge(x,y,0)
 c,l=parts(y)
 pred['ridge_split']=ridge(short[:,:,:4],c,0)+ridge(short[:,:,4:],l,0)
 for fp in sorted(R.glob('native*.npz')):
  n=fp.stem[6:]
  v=np.load(fp)['out'].astype(float);assert v.shape==(len(w),128,8)
  pred[n]=agg(v)
  sat=v[:,8:9]*(1-np.exp(-(np.arange(128)[None,:,None]+4.5)/16))/(1-np.exp(-12.5/16))
  pred[n+'_sat']=agg(sat)
  pred[n+'_ridge']=ridge(short,y,pred[n])
 assert len(pred)==42
 # Diagnostic hybrid: freeze the local reference, use only common prediction.
 for k in ['ridge_split','0_directed','0_directed_sat','0_full','0_raw']:
  pred[k+'_fixedlocal']=parts(pred[k])[0]+parts(pred['mean128'])[1]
 return pred
def review(pred):
 rows=[];pairs=[];stats={}
 for key,z in pred.items():
  assert z.shape==y.shape and np.isfinite(z).all()
  c,l=parts(y-z)
  for label,flag in [('cal',ca),('late',te),('steady',te&(np.ptp(w[:,:,1],axis=1)<100)),('moving',te&(np.ptp(w[:,:,1],axis=1)>=100))]:
   err=np.stack([abs(c).mean((1,2)),abs(l).mean((1,2)),abs(y-z).mean((1,2))],1)
   scores=by(err[flag],g[flag])
   rows.append([key,label,flag.sum(),len(scores),*scores.mean(0)])
   if label=='late':stats[key]=scores
 for base in ['persistence','ridge_split','mean128','0_full','0_separate','0_raw','0_uni','0_directed']:
  for k,z in stats.items():
   diff=z-stats[base]
   ci=np.quantile(diff[np.random.default_rng(108).integers(0,len(z),(5000,len(z)))].mean(1),[.025,.975],axis=0)
   for j,metric in enumerate(['common','local','probe']):
    pairs.append([base,k,metric,len(z),sum(diff[:,j]<0),diff[:,j].mean(),*ci[:,j]])
 pd.DataFrame(pairs,columns='base method metric runs better delta low high'.split()).to_csv(D/'error_pairs.csv',index=False,float_format='%.8f')
 p=pd.DataFrame(rows,columns='method subset windows runs common local probe'.split());p.to_csv(D/'errors.csv',index=False,float_format='%.8f')
 print(p[(p.subset=='late')&~p.method.str.startswith(('1','2','3'))].round(5).to_string(index=False))
if __name__=='__main__':
 pred=models();review(pred)
 atomic(R/'pred.npz',**pred)

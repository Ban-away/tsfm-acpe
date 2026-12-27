from base20 import *
def rank(d):return d.argsort(-1,kind='stable').argsort(-1,kind='stable').astype('int32')
def get(n=5,f=1):
 with np.load(R/f'top{n}_{f}.npz') as u:
  j,r,d=u['j'],u['r'],u['d']
 m=(r>=0).sum(1)>=3
 return j[m],r[m],d[m]
def rerank(features,j,r):
 rr,cc=np.where(r>=0)
 out=np.full(r.shape,np.inf)
 for h in range(0,len(rr),1024):
  s=rr[h:h+1024];c=cc[h:h+1024]
  out[s,c]=np.linalg.norm(features[j[s]]-features[r[s,c]],axis=1)
 return rank(out)
def select(cost,r,k=3):
 idx=cost.argsort(-1,kind='stable')[...,:k]
 ref=np.take_along_axis(np.broadcast_to(r,(*idx.shape[:-1],r.shape[-1])),idx,axis=-1)
 assert (ref>=0).all()
 return ref
def setup():
 lock=guard('rank')
 a,h,T=load();j,r,d=get()
 assert [sum(a[j,3]==k) for k in (1,2)]==[1374,5812]
 # Invalid slots rank last in every list.
 p=rank(d);recent=rank(np.where(r>=0,-a[r,2],np.inf))
 b=dict(physical=p,recent=recent,raw=p+rerank(((h-h[:,-30:].mean(1,keepdims=True))/limits).reshape(len(a),-1),j,r))
 for rd in range(4):
  x=np.load(R/f'emb{rd}.npy',mmap_mode='r')
  b['pre' if not rd else f'rand{rd}']=p+rerank(x,j,r)
 cache('prior',**b)
 print('COMPLETE',len(j),r.shape)
def sp_dist(Tj,Tr):
 # shape [..., queries, 8], [queries, candidates, 8]
 v=[]
 for c in range(8):
  u=shape(Tj,c)[...,None,:]-shape(Tr,c)
  v.append(np.einsum('...i,...i->...',u,u))
 return np.stack(v,-2)
def peer(Tj,Tr,r):
 return rank(np.where(r[:,None,:]>=0,sp_dist(Tj,Tr),np.inf))
def retrieve(b,T,j,r):
 P=peer(T[j],T[r],r)
 L=loc(T);out={}
 for k,cost in dict(near=b['physical'],**b).items():
  z=select(cost,r,1 if k=='near' else 3)
  out[k]=np.broadcast_to(z[:,None,:],(len(j),9,z.shape[-1]))
  if k not in ['near','recent']:
   refs=select(cost[:,None,:]+P,r[:,None,:])
   out[k+'_peer']=np.concatenate([z[:,None,:],refs],axis=1)
 return out
def metrics(a,T,j,sets):
 y=np.c_[T.mean(1),loc(T)];cols=np.arange(9)[None,:,None]
 res={}
 for k,z in sets.items():
  assert (a[z,2]<a[j,None,None,1]).all()
  if z.shape[-1]==3:assert (np.diff(np.sort(a[z,0],-1),axis=-1)>0).all()
  res[k]=y[j]-np.median(y[z,cols],axis=-1)
 return res
def compare():
 lock=guard('compare')
 a,h,T=load();j,r,d=get();b=dict(np.load(R/'prior.npz'))
 refs=retrieve(b,T,j,r);cache('selected',**refs)
 err=metrics(a,T,j,refs);cache('errors',**err)
 rows=[];pair=[]
 for period in [1,2]:
  m=a[j,3]==period;g=a[j[m],0]
  for metric in ['common','local']:
   results={}
   for k,v in err.items():
    u=abs(v[m,0]) if metric=='common' else abs(v[m,1:]).mean(1)
    results[k]=by(u,g)
    rows.append([period,metric,k,len(u),len(set(g)),results[k].mean(),u.mean(),np.quantile(u,.95)])
   for suffix in ['','_peer']:
    results['random'+suffix]=np.mean([results['rand'+str(t)+suffix] for t in (1,2,3)],axis=0)
   for k,l in [('pre','physical'),('pre','raw'),('pre','random'),('physical','near'),('physical_peer','physical'),('pre_peer','physical_peer'),('pre_peer','random_peer'),('pre_peer','raw_peer'),('pre_peer','pre'),('pre_peer','physical'),('recent','physical')]:
    x,y=results[k],results[l];delta=x-y
    ci=np.quantile(np.random.default_rng(2020).choice(delta,(5000,len(x))).mean(1),[.025,.975])
    pair.append([period,metric,k,l,x.mean(),y.mean(),100*(x.mean()/y.mean()-1),len(x),sum(delta<0),delta.mean(),*ci])
 write('mae',rows,'period metric model windows segments segment_mae pooled_mae p95')
 write('paired',pair,'period metric method baseline mae base_mae percent segments wins delta low high')
 print('COMPLETE')
if __name__=='__main__':setup();compare()

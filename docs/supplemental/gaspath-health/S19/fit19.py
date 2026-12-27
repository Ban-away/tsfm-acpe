from common19 import *
def phys(v,i,t):
 b=v[:,55:64,:7].mean(1)[i]
 now=v[i,t+64,:4];scale=(now[:,0]-b[:,0])/200
 assert np.min(abs(scale))>.29
 vals=v[i[:,None],t[:,None]+np.arange(17,65),:4]
 z=(vals-b[:,None,:4])/scale[:,None,None]
 phase=np.c_[t/96,np.sqrt(t/96),np.log1p(t),*[1-np.exp(-t/tau) for tau in [4,12,32,96]]]
 ctx=np.c_[b[:,0:4],b[:,4:6].mean(1),b[:,6],scale,abs(scale),np.sign(scale)]
 signal=np.column_stack([z[:,-k:,1:].mean(1) for k in [3,8,16]])
 base=np.c_[phase,ctx,signal,ctx*(1-np.exp(-t[:,None]/20))]
 extra=np.column_stack([np.einsum('ntc,t->nc',z[:,:,1:],w/w.sum()) for tau in (2,4,8,16,32,64) for w in [np.exp(np.arange(-47,1)/tau)]])
 j=47-delay(t,'stage')
 lag=np.stack([z[np.arange(len(t)),j[:,k]-h,k+2] for h in [0,1,2] for k in range(2)],1).reshape(len(t),3,2).mean(1)
 return dict(base=base,lowpass=extra,lag=lag,raw=z[:,:,1:].reshape(len(t),-1))
def weighted(g):
 _,idx,cnt=np.unique(g,return_inverse=True,return_counts=True)
 return 1/(cnt[idx]*len(cnt))
def group(v,g):return np.array([v[g==k].mean() for k in np.unique(g)])
def gram(f,tr,w,normalize):
 f=f.astype(float);f-=w@f[tr]
 if normalize:
  sd=np.sqrt(w@(f[tr]**2))
  f=f[:,sd>1e-6]/sd[sd>1e-6]
 f/=np.sqrt(w@np.sum(f[tr]**2,1))
 return f@f[tr].T
def solve(K,tr,cal,seg,scale,y):
 w=weighted(seg[tr]);root=np.sqrt(w);c=weighted(seg[cal])
 mu=w@(y[tr]/scale[tr]);tar=(y[tr]/scale[tr]-mu)*root
 lam=np.logspace(-7,0,15)
 e,U=np.linalg.eigh(K[tr]*root[None,:]*root[:,None])
 B=root[:,None]*(U@((U.T@tar)[:,None]/(e.clip(0)[:,None]+lam)))
 pred=(K@B+mu)*scale[:,None]
 loss=c@abs(pred[cal]-y[cal,None]);j=np.argmin(loss)
 return pred[:,j],lam[j],loss[j],root*0+B[:,j],mu
def fit(H):
 v,a,i,t,scale,y=data(H);g=a[i,1];tr,cal,test=[a[i,2]==k for k in range(3)]
 w=weighted(g[tr]);assert np.isclose(w.sum(),1)
 f=phys(v,i,t);base=gram(f.pop('base'),tr,w,True)
 out={};rows=[];wts={}
 def pred(name,K):
  z,reg,c,coef,m=solve(K,tr,cal,g,scale,y)
  out[name]=z;wts[name]=np.r_[m,coef]
  err=abs(z-y)
  rows.append([H,name,reg,c,group(err[test],g[test]).mean(),err[test].mean(),np.quantile(err[test],.95)])
 pred('base',base)
 for name,u in f.items():pred(name,(base+gram(u,tr,w,True))/2)
 for rd in range(4):
  for mode in (['sync','stage','fixed','reverse','wrong'] if not rd else ['sync','stage']):
   path=R/f'emb{H}_{rd}_{mode}.npy';u=np.load(path,mmap_mode='r')
   assert u.shape==(len(y),4,768) and np.isfinite(u).all()
   name=('pre' if not rd else 'r'+str(rd))+'_'+mode
   pred(name,(base+gram(u.reshape(len(y),-1),tr,w,False))/2)
 write('scores'+str(H),rows,'window method regularization cal_mae seg_mae point_mae point_p95')
 tmp=R/f'model{H}.tmp.npz';np.savez(tmp,**wts);tmp.replace(R/f'model{H}.npz')
 tmp=R/f'pred{H}.tmp.npz';np.savez(tmp,**out);tmp.replace(R/f'pred{H}.npz')
 print(pd.read_csv(D/f'scores{H}.csv').round(5).to_string(index=False))
if __name__=='__main__':
 lock=guard('fit')
 for H in [96,32]:fit(H)
 print('COMPLETE')

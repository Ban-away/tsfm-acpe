"""Additional sensitivity audit. Only consider predictors independent of all temperature inputs under test."""
from paired29 import result
from score29 import *
from anchor29 import feature
from stress29 import event
def main():
 lock=guard('slope')
 a=dict(np.load(R/'pair_index.npz'));g,f,h=[a[k] for k in ('g','f','h')]
 tr=f==0;c=f==1;i=f==2
 w=np.load(R/'pair_samples.npy',mmap_mode='r')
 u,seg,fold,t=load();x,y=signals(u[fold==0])
 B=solve(bank(x[:,:,:1]),y,seg[fold==0]);B[:,1:]=0
 def linear(z):return bank(z[:,:,1:2])[:,-16:].mean(1)@B[:,0]
 l=np.concatenate([linear(w[j:j+1024]) for j in range(0,len(w),1024)])
 X=np.column_stack([h[:,:12],l[1::2]-l[0::2]])
 # Cross-check against the two GPU caches plus reused entries.
 saved=np.load(R/'base0.npz')['linear'][:,1];jobs=dict(np.load(R/'pair_jobs.npz'))
 z=np.full(len(l),np.nan);z[jobs['i']]=saved[jobs['j']]
 for k in (0,1):
  o=np.load(R/f'pairs{k}.npz');z[o['ids']]=o['values'][:,0]
 assert abs(z-l).max()<1.e-8
 ev,off=event();prev,now=ev[0:1],ev[-1:]
 he=feature(prev,now)
 dyn=np.column_stack([he[:,:12],linear(now)-linear(prev)])
 tbl=[];case=[];quality=[]
 tt=(np.arange(480)+.5)
 curves={'flat_all':np.ones(480),'flat_current':(tt>=320).astype(float),
 'per_600s':tt/600,'per_hour':tt/3600,'per_day':tt/86400}
 truth=pd.read_csv(D/'pairlevel.csv').set_index('method')
 for m,n in [('linear',12),('thermal',13)]:
  U=X[:,:n];wt=counts(g[tr]);sd=np.sqrt(wt@(U[tr]**2)).clip(1.e-6);v=U/sd
  z=v[tr].T*wt;b=np.linalg.solve(z@v[tr]+.01*np.eye(n),z@h[tr,12])/sd
  e=h[:,12]-U@b;q=quantile(abs(e[c]),g[c])
  assert abs(q-truth.loc[m,'threshold'])<1.e-8
  pred=float((dyn[:,:n]@b)[0]);res=he[0,12]-pred
  case.append([m,he[0,12],pred,res,q,int(abs(res)>q)])
  for name,profile in curves.items():
   r=profile[-16:].mean()-profile[144:160].mean()
   for value in (2.,4.):
    mag=value*r
    if name.startswith('per'):assert abs(mag-value*320./{'per_600s':600,'per_hour':3600,'per_day':86400}[name])<1.e-9
    keep=abs(e[i])<=q
    a=np.stack([keep&(sg*e[i]+mag>q) for sg in (-1,1)],1)
    out=by(np.column_stack([~keep,a.mean(1),a.all(1)]),g[i])
    if name=='flat_current' and value==2:assert abs(out[:,2].mean()-truth.loc[m,'both'])<1.e-8
    if name=='flat_all':assert a.sum()==0
    j=np.flatnonzero(i)[::97]
    v0=w[j*2].copy();v1=w[j*2+1].copy()
    v0[:,:,9:]+=value*profile[None,:160,None];v1[:,:,9:]+=value*profile[None,-160:,None]
    feat=feature(v0,v1);us=np.column_stack([feat[:,:12],linear(v1)-linear(v0)])[:,:n]
    err=abs(feat[:,12]-us@b-e[j]-mag).max()
    assert err<1.e-7
    tbl.append([m,name,value,mag,len(out),len(j),err,*out.mean(0)])
 write('slope',tbl,'method profile amplitude effective groups verified max_error background detection both')
 write('paired_event',case,'method observed predicted residual threshold alarm')
 print('COMPLETE slope')
if __name__=='__main__':main()

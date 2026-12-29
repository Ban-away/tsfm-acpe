"""Independent CPU checks against the protected arrays. No individual outputs."""
from sample38 import np,pd,table,D,R
def main():
 a=np.load(R/'sample.npz');g=a['g'];p=a['p'];s=a['i'];h=a['h'];Y=a['Y']
 begin=np.flatnonzero(s==0)
 rank=np.cumsum(s==0)-1
 assert np.array_equal(g[begin[rank]],g)
 assert (begin[rank]+s==np.arange(len(g))).all()
 assert abs(h[:,-30:].mean(1)-a['Z']).max()<1.e-8
 assert (np.bincount(p)==[9841,7995,18081]).all()
 # Independent weighted least squares via stacked segment-demeaned arrays.
 lin=a['Z']/np.array([1000.,10.,1.])-np.array([5.,2.5,100.])
 q=np.column_stack([lin]+[lin[:,j]*lin[:,k] for j in range(3) for k in range(j,3)])
 vane=a['guide'][:,-30:].mean(1)
 src=np.load(R/'add0.npz');rows=[];lim=pd.read_csv(D/'limits.csv')
 for k,name in enumerate(['plain_three','corrected_three']):
  X=q if k==0 else np.c_[q,vane,vane**2,lin*vane[:,None]]
  xy=np.c_[X,Y];z=[]
  for j in range(28):
   v=xy[rank==j];z.append((v-v.mean(0))/np.sqrt(len(v)))
  z=np.vstack(z)
  beta=np.linalg.lstsq(z[:,:-3],z[:,-3:],rcond=None)[0]
  c=Y-X@beta
  comp=src[('v' if k else '')+'quadratic_none']
  err=abs(comp-c).max();assert err<1e-6
  cut=lim[lim.method==name].bound.values
  vals=[];hits=[];total=0
  for j in range(45,75):
   start=begin[j]
   prev=c[start-48:start].mean(0)
   res=c[(rank==j)&(s>=48)]-prev
   vals.append(abs(res).mean(0))
   both=(((res[:-1]>cut)&(res[1:]>cut))|((res[:-1]<-cut)&(res[1:]<-cut))).any(1)
   hits.append(both.mean());total+=both.sum()
  rows.append([name,err,*np.mean(vals,axis=0),total,np.mean(hits)])
 table('cpu',rows,'method residual_error T N P count segment')
 # Independent check of chronology and the ridge fit for the primary mixed model.
 checks=[];cut=begin[28]
 for card in (0,1):
  cache=np.load(R/f'enc{card}.npz')
  h0=np.load(f'runs/s21_codex/enc{card}.npz')['b']
  for m,feat in [('native',h0),('middle',cache['middle'])]:
   b=h-a['Z'][:,None]
   u=np.c_[b.reshape(len(b),4,16,3).mean(2).reshape(len(b),12),b[:,-1],np.ptp(h,1),abs(np.diff(h,axis=1)).mean(1),b[:,-8:].mean(1),b[:,-30:].std(1)]
   phys=np.c_[q,u,(u[:,:,None]*lin[:,None,:]).reshape(len(h),-1)]
   def norm(x):
    x=x.astype(float)
    return (x-x[:cut].mean(0))/x[:cut].std(0).clip(1e-8)/np.sqrt(x.shape[1])
   vals=np.column_stack([norm(phys),norm(feat)])
   v=np.column_stack([vals[:cut],Y[:cut]])
   for j in range(28):
    w=v[begin[j]:begin[j+1]]
    w-=w.mean(0);w/=np.sqrt(28*len(w))
   A=v[:,:-3];B=v[:,-3:]
   alpha=pd.read_csv(D/f'cv{card}.csv')
   assert (alpha[(alpha.method==m)&(alpha.select_T==1)].penalty.values==.0001).all()
   co=np.linalg.solve(A.T@A+np.eye(A.shape[1])*1.e-4,A.T@B[:,0])
   ct=Y[:,0]-vals@co
   pred=np.load(R/f'pred{card}.npz')[m][:,0]
   err=abs(ct-pred).max();assert err<1e-6,err
   checks.append([card,m,err])
 table('ridge',checks,'random method maximum_error')
if __name__=='__main__':main()

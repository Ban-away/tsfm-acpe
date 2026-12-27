from fit19 import *
from memory19 import extended_light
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
 u=extended_light(v,i,t)
 for name,xx in [('memory_read',u[:,:2]),('long_read',u[:,2:])]:pred(name,(base+gram(xx,tr,w,True))/2)
 for rd in range(4):
  for mode in (['sync','stage','memory','slow'] if not rd else ['sync','memory']):
   path=R/f'long{rd}_{mode}.npy';u=np.load(path,mmap_mode='r')
   assert u.shape==(len(y),4,768) and np.isfinite(u).all()
   name=('long_pre' if not rd else 'long_r'+str(rd))+'_'+mode
   pred(name,(base+gram(u.reshape(len(y),-1),tr,w,False))/2)
 write('extended'+str(H),rows,'window method regularization cal_mae seg_mae point_mae point_p95')
 tmp=R/f'moremodel{H}.tmp.npz';np.savez(tmp,**wts);tmp.replace(R/f'moremodel{H}.npz')
 tmp=R/f'morepred{H}.tmp.npz';np.savez(tmp,**out);tmp.replace(R/f'morepred{H}.npz')
 print(pd.read_csv(D/f'extended{H}.csv').round(5).to_string(index=False))
if __name__=='__main__':
 lock=guard('fit')
 fit(96)
 print('COMPLETE')

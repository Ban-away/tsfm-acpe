from measures import *
import h5py,itertools
def work(f):
 a=h5py.File(next(Path('../data/N-CMAPSS/data_set').glob('*'+f+'*.h5')))
 u=np.load(base/(f+'.npz'))['info']
 records=json.load(open(base/(f+'.json')))
 tt=[];xx=[];yy=[];rows=[]
 for sp in ['dev','test']:
  w=a['W_'+sp][:];z=a['X_s_'+sp][:];t=a['T_'+sp][:]
  for part,split,j,c,b,n,hs,ph,elapsed in records:
   if split!=sp:continue
   ends=np.arange(127,n,60)
   ij=(b+ends[:,None]+np.arange(-59,1)).ravel()
   r=z[ij];p=w[ij]
   assert (r>0).all()
   T=p[:,3];P=r[:,5]
   x=np.column_stack([p[:,1],p[:,2],T,P,r[:,11]/np.sqrt(T),r[:,12]/np.sqrt(T),r[:,13]*np.sqrt(T)/P])
   y=np.log(np.column_stack([r[:,:4]/T[:,None],r[:,[4,6,7,8,9,10]]/P[:,None]]))
   xx.append(x.astype('f'));yy.append(y.astype('f'))
   tt.extend([t[b]]*len(ends))
   rows.extend([[part,j,c,e] for e in ends])
  del w,z,t
 assert np.array_equal(rows,u[:,[0,1,2,5]])
 tr=u[:,0]==0;ev=~tr
 X=np.vstack(xx);Y=np.vstack(yy)
 assert np.isfinite(X).all() and np.isfinite(Y).all()
 for key,n in [('env',4),('sensor',7)]:
  z=X[:,:n];ids=np.flatnonzero(tr.repeat(60))[::10]
  mean=z[ids].mean(0,dtype='d');sd=z[ids].std(0,dtype='d')
  def phi(i):
   d=(z[i]-mean)/sd
   return np.column_stack([np.ones(len(d))]+[d[:,idx].prod(1) for k in [1,2,3] for idx in itertools.combinations_with_replacement(range(n),k)])
  h=phi(ids)
  beta=np.linalg.solve(h.T@h+.001*np.eye(h.shape[1]),h.T@Y[ids])
  out=[]
  for j in range(0,len(u),500):
   i=slice(j*60,(j+500)*60);e=Y[i]-phi(i)@beta
   out.append(np.median(e.reshape(-1,60,10),axis=1))
  E=np.vstack(out);assert np.isfinite(E).all()
  np.savez_compressed(f+'.'+key+'.npz',e=E,mean=mean,sd=sd,beta=beta)
 np.save(f+'.truth.npy',np.array(tt))
 print(f,len(u),'ok')
for f in sys.argv[1:]:work(f)
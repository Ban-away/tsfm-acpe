from data23 import *
def main():
 guard=lock('mapping')
 m=pd.read_pickle('runs/sec_v4/minmask.pkl')
 b=dict(np.load(R/'holds.npz'));a=arrays()
 tm=m.index.to_numpy(dtype='datetime64[m]').astype(int)
 usable=m.usable.to_numpy()
 keep=b['prior'].copy()
 for seg in np.unique(b['g']):
  idx=np.flatnonzero((b['g']==seg)&~b['prior'])
  if len(idx):keep[idx[np.linspace(0,len(idx)-1,min(len(idx),5)).astype(int)]]=True
 s=b['t'][keep];out=np.zeros((len(s),160,19));rows=[]
 paths=sorted((R/'monthly').glob('??????.npy'));prev=None
 def load(i):return np.load(paths[i],mmap_mode='r')
 for i in range(len(paths)):
  x=load(i);u=x[:,0].astype(int)
  if prev is not None:assert u[0]>prev
  prev=u[-1]
  assert (np.diff(u)>0).all()
  valid=usable[np.searchsorted(tm,u//60)]&np.isfinite(x).all(1)&(x[:,2]>=1200)&(x[:,5]>=10000)&(x[:,10]>=7000)
  c=x[valid,1];p=x[valid,2]
  rows.append([int(period(u[0])),len(x),len(p),sum(abs(c-p)>100),sum(c<60),sum((c<60)&(p>3000))])
  j=np.flatnonzero((s>=u[0])&(s<=u[-1]))
  if len(j):
   z=np.concatenate([load(i-1)[-64:] if i else x[:0],x,load(i+1)[:96] if i+1<len(paths) else x[:0]])
   y=z[np.searchsorted(z[:,0],s[j])[:,None]+np.arange(-64,96)]
   assert (np.diff(y[:,:,0],axis=1)==1).all()
   out[j]=full(y)
 a1=pd.DataFrame(rows,columns='period rows qualified gap_above100 cmd_below60 low_cmd_power_above3000'.split()).groupby('period').sum()
 assert a1.qualified.sum()==pd.read_csv(D/'coverage.csv').usable_second[0]
 print(a1.to_string())
 a1.to_csv(D/'command.csv')
 assert np.allclose(contfeat(out),b['X'][keep])
 assert np.allclose(out[:,64:,9].reshape(len(s),6,16).mean(2)-out[:,56:64,9].mean(1,keepdims=True),b['y'][keep])
 atomic(R/'hold_audit.npz',j=np.flatnonzero(keep),w=out)
 old=tb.time.values.astype('datetime64[s]').astype(int)
 _,i,j=np.intersect1d(a['t'],old,return_indices=True)
 assert np.array_equal(a['g'][i],tb.seg.values[j])
 print('verified',len(s),'recovered raw',len(i),'max difference',np.max(abs(a['w'][i,:96]-raw[j,192:288])))
 assert np.allclose(a['w'][i,:96],raw[j,192:288],atol=1e-8,rtol=0)
 print('COMPLETE')
if __name__=='__main__':main()

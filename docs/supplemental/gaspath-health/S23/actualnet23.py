from net23 import model,infer,torch
from fit23 import *
def run(worker):
 guard=lock('real'+str(worker));m=model()
 a=dict(np.load(R/'actual.npz'));ix=np.arange(worker,len(a['t']),2)
 t=a['t'][ix];w=a['w'][ix];prior=arrays();q=np.load(R/'triple.npz')
 _,i,j=np.intersect1d(t,prior['t'],return_indices=True)
 rows=[]
 for k in range(1,7):
  path=R/('actual%d_%d.npz'%(worker,k))
  if path.exists():
   z=np.load(path);assert np.array_equal(z['t'],t);rows.append([worker,k,*z['audit']]);continue
  matched=(prior['ok96'][j]|(k<=2))
  p=i[matched];r=j[matched]
  assert np.allclose(w[p,:64+k*16,1:],prior['w'][r,:64+k*16,1:])
  v=np.zeros((len(w),11));v[p]=q['values'][r,k-1]
  choices=np.setdiff1d(np.arange(len(w)),p)
  for start in range(0,len(choices),16):
   b=choices[start:start+16]
   v[b]=infer(m,w[b,:64+16*k],'triple')[0]
  assert np.isfinite(v).all()
  audit=[len(w),len(p),len(choices)]
  atomic(path,t=t,v=v,audit=audit)
  print(worker,k,audit)
  rows.append([worker,k,*audit])
 write('real_audit'+str(worker),rows,'worker patch events cached inferred')
 print('COMPLETE',worker)
if __name__=='__main__':run(int(sys.argv[1]))

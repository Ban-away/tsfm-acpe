from base24 import *
from net23 import model,infer,torch
def run(worker):
 guard=lock('gpu'+str(worker));m=model()
 a,ix,counts=source()
 w=a['w'][ix];rows=[]
 mode=['forward','reverse'][worker]
 path=R/(mode+'.npz')
 if path.exists():
  z=np.load(path);assert np.array_equal(ix,z['ix']);rows.append([mode,*z['audit']])
 else:
  fn=m.encoder._construct_and_invert_group_time_mask
  def mask(*args,**kw):
   v=fn(*args,**kw)
   order=([0,1,1,2]+[3]*8) if mode=='forward' else ([0,3,3,2]+[1]*8)
   group=torch.as_tensor(order,device=v.device).repeat(v.shape[-1]//12)
   return v.masked_fill(group[:,None]<group[None,:],torch.finfo(v.dtype).min)
  m.encoder._construct_and_invert_group_time_mask=mask
  v=np.full((len(ix),6,11),np.nan);err=blocked=0.
  for k in range(1,7):
   idx=np.flatnonzero(counts>=k)
   for q in range(0,len(idx),16):
    z=idx[q:q+16];x=w[z,:64+k*16]
    v[z,k-1]=infer(m,x,'triple')[0]
    if q==0:
     b=x.copy();b[:,64:,4:]+=88.
     err=max(err,abs(infer(m,b,'triple')[0]-v[z,k-1]).max())
     b=x.copy()
     if mode=='forward':
      b[:,:64,-1]+=1;b[:,:64,-2]-=1;sel=slice(0,3)
     else:
      b[:,:64,4]+=500;sel=slice(2,11)
     blocked=max(blocked,abs(infer(m,b,'triple')[0][:,sel]-v[z,k-1,sel]).max())
  m.encoder._construct_and_invert_group_time_mask=fn
  audit=[len(ix),counts.sum(),0,err,blocked]
  assert err<1e-6 and blocked<1e-5
  rows.append([mode,*audit]);atomic(path,ix=ix,v=v,audit=audit)
 print(mode,rows)
 full=np.load(O/'actual.npz')
 wh=full['w'][worker::2];times=full['t'][worker::2]
 _,i,j=np.intersect1d(times,a['t'],return_indices=True)
 cache=np.load(O/'power.npz');assert np.array_equal(cache['t'],a['t'])
 for k in range(1,7):
  path=R/('actual%d_%d.npz'%(worker,k))
  if path.exists():
   z=np.load(path);assert np.array_equal(z['t'],times);rows.append(['power'+str(k),*z['audit']]);continue
  matched=(a['ok96'][j]|(k<=2));p=i[matched];r=j[matched]
  assert np.allclose(wh[p,:64+k*16,1:],a['w'][r,:64+k*16,1:])
  v=np.empty((len(wh),11));v[p]=cache['values'][r,k-1]
  choices=np.setdiff1d(np.arange(len(wh)),p);err=0.
  for start in range(0,len(choices),16):
   b=choices[start:start+16];x=wh[b,:64+16*k]
   v[b]=infer(m,x,'power')[0]
   if start==0:
    q=x.copy();q[:,64:,2:]+=77.
    err=max(err,abs(infer(m,q,'power')[0]-v[b]).max())
  assert np.isfinite(v).all() and err<1e-6
  audit=[len(wh),len(choices),len(p),err,0]
  atomic(path,t=times,v=v,audit=audit)
  print(worker,k,audit)
  rows.append(['power'+str(k),*audit])
 write('audit'+str(worker),rows,'model events inferred cached hidden_error forbidden_effect')
 print('COMPLETE',worker)
if __name__=='__main__':run(int(sys.argv[1]))

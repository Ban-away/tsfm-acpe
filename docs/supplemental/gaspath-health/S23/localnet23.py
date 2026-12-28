from net23 import model,infer,torch,Chronos2Model
from fit23 import *
def run(worker):
 guard=lock('scope'+str(worker));a=arrays()
 short=select(a,32);long=select(a,96);ix=np.union1d(short,long)
 steps=np.where(np.isin(ix,long),6,2)
 w=a['w'][ix];rows=[]
 base=model()
 jobs=[['separate','alone','random1'],['no_power','random2','random3']][worker]
 for mode in jobs:
  path=R/(mode+'.npz')
  if path.exists():
   rows.append([mode,*np.load(path)['audit']]);continue
  if mode.startswith('random'):
   torch.manual_seed(20260+int(mode[-1]));m=Chronos2Model(base.config).cuda().eval().requires_grad_(False)
  else:m=base
  fn=m.encoder._construct_and_invert_group_time_mask
  def mask(*args,**kwargs):
   v=fn(*args,**kwargs)
   if mode.startswith('random'):return v
   r=torch.arange(v.shape[-1],device=v.device)%12;q=r[:,None];u=r[None,:]
   bad=((q<4)&(u>=4))|((q>=4)&(u>0)&(u<4))
   if mode in ('separate','alone'):bad=bad|((q==0)&(u!=0))
   if mode=='alone':bad=bad|((q>=4)&(u>=4)&(q!=u))
   if mode=='no_power':bad=bad|((q>=4)&(u==0))
   return v.masked_fill(bad,torch.finfo(v.dtype).min)
  m.encoder._construct_and_invert_group_time_mask=mask
  if mode=='separate':
   x=w[:16,:80];b=x.copy();b[:,:64,4]+=500
   mode='relay'
   via=abs(infer(m,b,'triple')[0][:,3:]-infer(m,x,'triple')[0][:,3:]).max()
   mode='separate'
   print('indirect relay',via)
   write('relay',[[via]],'indirect_effect')
  v=np.full((len(ix),6,11),np.nan);err=0.
  for k in range(1,7):
   idx=np.flatnonzero(steps>=k)
   for q in range(0,len(idx),16):
    z=idx[q:q+16];x=w[z,:64+k*16]
    v[z,k-1]=infer(m,x,'triple')[0]
    if q==0 and not mode.startswith('random'):
     b=x.copy();b[:,:64,4]+=500
     err=max(err,abs(infer(m,b,'triple')[0][:,3:]-v[z,k-1,3:]).max())
     if mode=='no_power':
      b=x.copy();b[:,64:,1]+=500
      err=max(err,abs(infer(m,b,'triple')[0][:,3:]-v[z,k-1,3:]).max())
  m.encoder._construct_and_invert_group_time_mask=fn
  audit=[len(ix),steps.sum(),err];assert err<1e-5
  rows.append([mode,*audit]);atomic(path,idx=ix,v=v,audit=audit)
  print(mode,audit)
 write('local_audit'+str(worker),rows,'model events endpoints prohibited_leak')
 print('COMPLETE',worker)
if __name__=='__main__':run(int(sys.argv[1]))

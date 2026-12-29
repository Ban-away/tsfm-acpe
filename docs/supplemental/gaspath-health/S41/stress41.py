from fit41 import *
from embed41 import Model
@torch.inference_mode()
def main(card):
 assert torch.cuda.device_count()==1
 lock=open(R/f'stress{card}.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (D/f'stress{card}.csv').exists():return
 d=o.data();h,F=history()
 ids=np.concatenate([np.linspace(u+49,v-1,4,dtype=int) for u,v in zip(d['first'][45:],d['last'][45:])])
 h=h[ids];F=F[ids];assert (d['p'][ids]==2).all()
 m=Model(card);cache=np.load(R/f'fit{card}.npz');q=stat(h)
 def get(x):
  a=m.encode(h,x);w=stat(x[:,:,None])
  ans={}
  for key in cache.files:
   if not key.startswith('beta_chosen_'):continue
   name=key[12:]
   features=q if name=='stats3' else np.c_[q,w] if name=='stats4' else np.c_[q,w,a[name[5:]]] if name.startswith('plus_') else a[name]
   ans[name]=features@cache[key][:,0]
  return ans
 ref=get(F);rows=[]
 # The estimated contribution is centred by a training constant that cancels in all differences.
 for key,x in ref.items():
  y=d['c'][ids,0]-cache['chosen_'+key][ids,0]
  assert np.ptp(x-y)<1.e-4,(key,np.ptp(x-y))
 for z,df in [(2,10),(20,100)]:
  for t in (1,8,16,30,48,64):
   b=[]
   for sign in [-1,1]:
    x=F.copy();x[:,-t:]+=sign*df;val=get(x)
    b.append({k:1-(v-ref[k])/(sign*z*min(30,t)/30) for k,v in val.items()})
   for key in ref:
    r=np.r_[b[0][key],b[1][key]]
    if t==64:assert np.max(abs(r-1))<1.e-5
    rows.append([key,z,df,t,len(r),r.mean(),np.quantile(r,.05),np.quantile(r,.95),abs(r-1).mean(),(r<0).mean(),np.max(abs(r-1))])
 save(f'stress{card}',rows,'method shift_T shift_F minutes trials mean q05 q95 mean_abs_change reversed worst_change')
 print('done',flush=True)
if __name__=='__main__':main(int(sys.argv[1]))

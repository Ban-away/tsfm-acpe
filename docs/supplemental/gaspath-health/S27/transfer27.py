"""Apply locked local heads at a different grid, with no overlapping seconds with S26."""
from encode27 import extract
from eval27 import *
from fit27 import model,torch,Readout,ten,nn
import time
def records():
 a=np.load('runs/s23_codex/actual.npz');x=np.load('runs/s24_codex/actual96.npz')
 b=np.load(O/'aligned.npz')
 t=a['t'];u=b['t'];assert np.array_equal(a['f'],x['f']) and np.array_equal(a['g'],x['g'])
 i=np.searchsorted(u,t);v=np.minimum(abs(t-u[(i-1).clip(0)]),abs(t-u[i.clip(max=len(u)-1)]))
 keep=(v>=160)&(a['f']==2)
 assert not np.isin(a['g'][keep],b['g'][b['f']<2]).any() and np.min(np.diff(t))>=160
 assert keep.sum()==10239 and np.array_equal(a['w'][:,:,1],x['p'])
 return a,x,keep,~np.isin(a['g'][keep],b['g']),v[keep]
def cases(n):
 t=np.arange(96)+.5
 for tag,h,offset in [('full',96,0),('late',96,32),('random',96,-1),('tenmin',600,0),('pair',96,0),('opposed',96,0)]:
  onset=np.random.default_rng(202627).integers(0,96,n) if offset<0 else np.full(n,offset)
  y=np.clip((t[None,:]-onset[:,None])/h,0,1)*2.
  delta=np.column_stack([y[:,16:32].mean(1),y[:,80:96].mean(1)])
  K=np.eye(8)
  if tag in ['pair','opposed']:K+=np.roll(np.eye(8),-1,axis=1)*(1 if tag=='pair' else -1)
  K=np.concatenate([-K,K],0)
  yield tag,delta,K
@torch.inference_mode()
def run(card):
 guard=lock('transfer'+str(card));start=time.time()
 a,x,b,short,gap=records()
 w=a['w'][b][card::2];n=len(w)
 raw=(x['y']-x['power'])[b][card::2][:,[1,5],3:]
 assert np.isfinite(raw).all()
 m=model();tower=nn.Sequential(m.encoder.block[-1].layer[2],m.encoder.final_layer_norm)
 H=torch.empty((n,2,8,768),device='cuda')
 ts=a['t'][b][card::2]
 for ix,k in enumerate([2,6]):
  dst=R/f'transfer{k}_{card}.npz'
  key=sig(__file__,D/'encode27.py',Path('runs/s24_codex/actual96.npz'))
  if dst.exists():
   u=np.load(dst);assert u['sig']==key and np.array_equal(ts,u['t'])
   H[:,ix]=ten(u['hidden']);continue
  err=0.;width=np.empty((n,8))
  orig=x['power'][b][card::2,k-1,3:]
  for j in range(0,n,32):
   sel=slice(j,j+32);h,width[sel],v,_=extract(m,w[sel],k)
   H[sel,ix]=ten(h);err=max(err,abs(v-orig[sel]).max())
  assert err<.002
  save(dst,sig=key,t=ts,hidden=H[:,ix].cpu().numpy(),width=width,err=err);print('extract',k,n,err,round(time.time()-start))
 for mode in ('inside','outside','blind'):
  nets=[]
  for seed in seeds:
   u=Readout(mode).cuda()
   z=torch.load(R/(mode+str(seed)+'.pt'),weights_only=True,map_location='cpu')
   u.load_state_dict(z['weights']);u.eval();nets.append(u)
  def compute(r):
   parts=[]
   for start0 in range(0,n,160):
    end=min(n,start0+160)
    h=H[start0:end].reshape(-1,8,768).repeat(len(r),1,1)
    inp=ten(r[:,start0:end]).reshape(-1,8)
    f=torch.stack([net(h,None,inp,tower) for net in nets]).mean(0)
    parts.append(f.reshape(len(r),-1,2,8))
   return torch.cat(parts,1).cpu().numpy()
  target=R/f'validation_{mode}_{card}.npz';key=sig(__file__,D/'fit27.py',*[R/(mode+str(s)+'.pt') for s in seeds])
  if target.exists():
   u=np.load(target);assert u['sig']==key and np.array_equal(ts,u['t']);continue
  clean=compute(raw[None])[0];out={'clean':clean}
  if mode!='blind':
   for tag,delta,K in cases(b.sum()):
    pert=raw[None]+delta[None,card::2,:,None]*(K-K.mean(1,keepdims=True))[:,None,None,:]
    value=compute(pert)
    if tag=='full':
     eps=max(abs(value[k,:,:,k%8]-clean[:,:,k%8]).max() for k in range(16))
     assert eps<.0002;out['eps']=eps
    out[tag]=value
  save(target,t=ts,sig=key,**out);print('tested',mode,n,round(time.time()-start))
 print('COMPLETE',card)
if __name__=='__main__':run(int(sys.argv[1]))

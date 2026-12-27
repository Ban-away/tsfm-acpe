from common5 import *
import torch, time, fcntl, hashlib
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(1)
D=Path('reports/s8_codex'); R=Path('runs/s8_codex')
rd=int(sys.argv[1]);assert rd in [0,1]
lock=(R/f'fit{rd}.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
c=np.load(O/'selected.npz')['cuts']
fit=last<c[1];cal=(first>=c[1])&(last<c[2]);te=first>=c[2]
assert [fit.sum(),cal.sum(),te.sum()]==[63244,49262,109629]
small=fit&np.isin(s,np.unique(s[fit])[:20])
assert len(np.unique(s[small]))==20 and last[small].max()<first[fit&~small].min()
Y=y[q]-y[q-5]
assert abs(Y[:,3:].sum(1)).max()<1e-6
def features():
 now=x[q]
 short=np.column_stack([now,now[:,0]-now[:,1],*(now-x[q-i] for i in [1,5]),now-x[q[:,None]-np.arange(1,6)].mean(1)])
 seq=x[q[:,None]-np.arange(63,-1,-1)]-now[:,None]
 return short,seq.reshape(n,-1)
short,seq=features()
check='--check' in sys.argv
def device(t):return torch.as_tensor(t,dtype=torch.float32,device='cuda')
def stand(a,m):
 return device(np.clip((a-a[m].mean(0))/np.maximum(a[m].std(0),1e-5),-8,8))
if check:
 cache=None
else:
 assert (R/f'encoder{rd}.ok').exists()
 cache=device(np.load(R/f'layers{rd}.npy').reshape(n,12,128))*np.sqrt(768.)
 assert torch.isfinite(cache).all()
def close_sum(z):
 return torch.cat((z[:,:3],z[:,3:]-z[:,3:].mean(1,keepdim=True)),1)
class Net(nn.Module):
 def __init__(self,kind):
  super().__init__()
  self.kind=kind
  p=short.shape[1]
  self.heads=nn.ModuleList(nn.Sequential(nn.Linear(p+32,48),nn.SiLU(),nn.Linear(48,k)) for k in (1,2,8))
  self.proj=nn.Sequential(nn.Linear(256 if kind=='raw' else 128,32),nn.LayerNorm(32),nn.SiLU())
  if kind in ('shared','branch','split'):
   groups={'shared':1,'branch':3,'split':4}[kind]
   self.keys=nn.Linear(32,16,bias=False)
   self.queries=nn.Linear(p,16,bias=True)
   self.offset=nn.Parameter(torch.zeros(groups,16))
   self.bias=nn.Parameter(torch.zeros(groups,12))
 def forward(self,h,z):
  a=self.proj(z)
  if self.kind in ('raw','last'):
   u=a[:,None,:].expand(-1,3,-1)
  else:
   weights=((self.queries(h)[:,None,:]+self.offset)@self.keys(a).transpose(1,2)/4+self.bias).softmax(-1)
   u=weights@a
   if self.kind=='split':
    mech=self.heads[1]
    sp=mech(torch.cat([h,u[:,1]],1))[:,:1]
    pr=mech(torch.cat([h,u[:,3]],1))[:,1:]
    return close_sum(torch.cat([self.heads[0](torch.cat([h,u[:,0]],1)),sp,pr,self.heads[2](torch.cat([h,u[:,2]],1))],1))
   u=u.expand(-1,3,-1)
  return close_sum(torch.cat([l(torch.cat([h,u[:,i]],1)) for i,l in enumerate(self.heads)],1))
if check:
 for name in ['raw','last','branch','shared','split']:
  net=Net(name)
  out=net(torch.randn(16,short.shape[1]),torch.randn(*{'raw':[16,256],'last':[16,128]}.get(name,[16,12,128])))
  assert out.shape==(16,11) and abs(out[:,3:].sum(1)).max()<1e-5
 h=torch.randn(16,short.shape[1]);z=torch.randn(16,12,128)
 torch.manual_seed(42);joint=Net('branch')
 torch.manual_seed(42);sep=Net('split')
 assert torch.allclose(joint(h,z),sep(h,z),atol=1e-6)
 print('shapes and split',short.shape,seq.shape,small.sum(),fit.sum(),cal.sum(),te.sum());quit()
sig=hashlib.sha256(Path(__file__).read_bytes()+(R/f'encoder{rd}.ok').read_bytes()+Y.tobytes()+s.tobytes()+c.tobytes()).hexdigest()
for size,m in [('full',fit),('few',small)]:
 h=stand(short,m);zraw=stand(seq,m)
 tr=I[m];ev=I[cal|te]
 scale=np.maximum(np.median(abs(Y[m]),0)*1.4826,[.05,1,.1,*([.05]*8)])
 scale[3:]=np.median(scale[3:])
 ys=device(Y/scale)
 def done(name,seed):
  f=R/f'{size}_{name}_{seed}.npz'
  if f.exists():
   assert np.load(f)['sig'].item()==sig;return None
  return f
 def write(f,yp,seed,kind):
  arr=yp.detach().cpu().numpy()*scale
  assert np.isfinite(arr).all() and abs(arr[:,3:].sum(1)).max()<1.e-4
  dump(f,idx=ev,pred=arr.astype(np.float32),sig=sig,seed=seed,kind=kind)
  print(f.name,'done',flush=True)
 if rd==0:
  f=done('ridge',0)
  if f:
   A=np.column_stack([np.ones(n),h.cpu().numpy()]);B=A[m]
   w=np.linalg.solve(B.T@B+np.eye(A.shape[1])*.01,B.T@(Y[m]/scale))
   write(f,close_sum(device(A[ev]@w)),0,'ridge')
 _,ix,cnt=np.unique(s[tr],return_inverse=True,return_counts=True)
 p=1/cnt[ix];p=p/p.sum()
 for seed in [42,123,789]:
  ids=torch.as_tensor(np.random.default_rng(seed).choice(tr,size=(600,256),p=p),device='cuda')
  for how in ['last','shared','branch','split']+(['raw'] if (seed==123)==bool(rd) else []):
   kind=how if how=='raw' else ['pre_','rand_'][rd]+how
   f=done(kind,seed)
   if f is None:continue
   torch.manual_seed(seed)
   net=Net(how).cuda()
   z=zraw if how=='raw' else (cache[:,-1] if how=='last' else cache)
   opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
   for a in ids:
    opt.zero_grad(set_to_none=True)
    err=F.smooth_l1_loss(net(h[a],z[a]),ys[a],reduction='none',beta=.7)
    loss=(err[:,0]+err[:,1:3].mean(1)+err[:,3:].mean(1)).mean()/3
    loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True);opt.step()
   with torch.inference_mode():
    yp=torch.cat([net(h[a],z[a]) for a in torch.as_tensor(ev,device='cuda').split(1024)])
   ck=f.with_suffix('.partial.pt')
   torch.save({'net':net.state_dict(),'sig':sig,'kind':kind,'seed':seed,'scale':scale.tolist()},ck);ck.replace(f.with_suffix('.pt'))
   write(f,yp,seed,kind)
print('COMPLETE',rd)

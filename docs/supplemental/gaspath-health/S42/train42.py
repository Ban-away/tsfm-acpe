"""Train only the added memory branch. Native forecasting head is kept frozen."""
from cache42 import *
from torch import nn
import torch.nn.functional as F
modes=['inside','outside','relative','hidden']
seeds=[420,421]
steps=[1,2,4,8,12]
def descriptor(x,s):
 states=torch.stack([x[:,-k:].mean(1) for k in [3,6,18,48]],1)/s
 return torch.asinh(torch.cat([states,states-states[:,:1]],2))
class Read(nn.Module):
 def __init__(self,mode):
  super().__init__()
  self.mode=mode
  self.q=nn.Linear(768,24);self.k=nn.Linear(6,24);self.v=nn.Linear(6,24)
  self.rank=nn.Parameter(torch.randn(1,4,24)*.1)
  self.role=nn.Parameter(torch.randn(1,3,1,24)*.1)
  self.horizon=nn.Parameter(torch.randn(1,1,3,24)*.1)
  self.mix=nn.Sequential(nn.Linear(48,24),nn.SiLU(),nn.Linear(24,768,bias=False))
  nn.init.zeros_(self.mix[-1].weight)
 def forward(self,m,z,loc,scale,ds,read=False):
  if self.mode=='relative':ds=torch.cat([torch.zeros_like(ds[:,:,:3]),ds[:,:,3:]],-1)
  if self.mode=='hidden':ds=torch.zeros_like(ds)
  rms=z.square().mean(-1,keepdim=True).sqrt().clamp_min(1.e-9)
  Q=torch.tanh(self.q(z/rms)+self.role+self.horizon).flatten(1,2)
  K=self.k(ds)+self.rank;V=self.v(ds)+self.rank
  w=torch.softmax((Q@K.transpose(1,2))/np.sqrt(24.),dim=-1)
  shift=self.mix(torch.cat([Q,w@V],-1)).reshape_as(z)*rms
  ff=m.encoder.block[-1].layer[2]
  h=ff(z)+shift if self.mode=='outside' else ff(z+shift)
  y=unpack(points(m,m.encoder.final_layer_norm(h),loc,scale))
  return (y,w) if read else y
def dataset(card,d):
 cache=np.load(R/f'cache{card}.npz')
 t=lambda a:torch.as_tensor(a,device='cuda',dtype=torch.float32)
 x=t(d['x']);g=d['g'];y=t(d['y'])
 s=t(np.median(d['x'][d['p']==0].std(1),axis=0))
 wt=t(1./np.bincount(g)[g])
 ds=descriptor(x,s)
 return [t(cache[k]) for k in ('z','loc','scale')]+[ds],y,s,wt,t(cache['median'])
def main(card):
 assert card in [0,1] and torch.cuda.device_count()==1
 lock=guard(f'train{card}');net=net21(card)
 d=data();args,y,s,wt,native=dataset(card,d)
 train=np.flatnonzero(d['p']==0);cal=np.flatnonzero(d['p']==1)
 assert np.array_equal(train,np.arange(9085)) and min(cal)>max(train)
 rows=[];pred={};attn=[];dest=R/f'train{card}.npz'
 key=hashlib.sha256(Path(__file__).read_bytes()+(D/'adapter.md').read_bytes()).hexdigest()
 if dest.exists():
  assert np.load(dest)['key'].item()==key;return
 for seed in seeds:
  for mode in modes:
   uid=f'{mode}_{seed}';path=R/f'tmp{card}_{uid}.npz'
   if path.exists():
    a=np.load(path);assert a['key'].item()==key
    pred[uid]=a['y'];rows+=[[mode,seed,*r] for r in a['rows']];attn+=[[mode,seed,*r] for r in a['attn']];continue
   torch.manual_seed(seed);rng=np.random.default_rng(seed)
   model=Read(mode).cuda();opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.01)
   def run(idx,w=False):return model(net,*(v[idx] for v in args),read=w)
   def loss(z,idx):return ((z-y[idx]).abs()/s).mean((1,2))
   with torch.no_grad():
    err=float(abs(run(train[:32])-native[:32]).max())
    assert err<.001
   best=float('inf');hist=[];state=None
   for epoch in range(1,13):
    order=rng.permutation(train)
    for lo in range(0,len(train),192):
     idx=order[lo:lo+192]
     out=run(idx)
     value=(loss(out,idx)*wt[idx]).mean()*(len(train)/28)
     opt.zero_grad(set_to_none=True);value.backward()
     nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
     opt.step()
    if epoch in steps:
     with torch.no_grad():
      errs=torch.cat([loss(run(idx),idx) for idx in np.array_split(cal,32)])
      score=float(errs@wt[cal]/17);hist.append([epoch,score,0,err])
      if score<best:
       best=score;chosen=epoch;state={k:t.detach().clone() for k,t in model.state_dict().items()}
   model.load_state_dict(state)
   hist[steps.index(chosen)][2]=1
   with torch.no_grad():
    z,w=zip(*(run(idx,True) for idx in np.array_split(np.arange(len(y)),150)))
    z=torch.cat(z);w=torch.cat(w);assert torch.isfinite(z).all()
    assert abs(float(loss(z[cal],cal)@wt[cal]/17)-best)<1e-5
    # Translate histories while retaining their native shapes, and likewise lock location for a pure reference change.
    ids=np.flatnonzero(d['p']==2)
    h=torch.tensor([2.,20.,2.],device='cuda')
    def shifted(j):
     vec=descriptor(torch.as_tensor(d['x'][j],device='cuda',dtype=torch.float32)+h,s)
     return model(net,args[0][j],args[1][j]+h,args[2][j],vec)-z[j]-h
    translated=torch.cat([shifted(j) for j in np.array_split(ids,80)]).cpu().numpy()
    summary=[]
    for l,t in enumerate('TNP'):
     weight=mean(w[ids].cpu().numpy()[:,l*3:l*3+3].mean(1),d['g'][ids]).mean(0)
     summary.append([l,*weight,float(abs(translated[:,:,l]).mean()),float(np.quantile(abs(translated[:,:,l]),.99))])
    result=z.cpu().numpy()
   pred[uid]=result
   torch.save(model.state_dict(),R/f'adapter{card}_{uid}.pt')
   save(f'tmp{card}_{uid}',key=key,rows=np.asarray(hist),attn=np.asarray(summary),y=result)
   rows+=[[mode,seed,*r] for r in hist];attn+=[[mode,seed,*r] for r in summary]
   print(card,uid,chosen,best,flush=True)
 table(f'train{card}',rows,'method seed epoch calibration selected init_error')
 table(f'attention{card}',attn,'method seed channel recent30 recent60 recent180 recent480 shift_mae shift_q99')
 save(f'train{card}',key=key,**pred);print('done',flush=True)
if __name__=='__main__':main(int(sys.argv[1]))

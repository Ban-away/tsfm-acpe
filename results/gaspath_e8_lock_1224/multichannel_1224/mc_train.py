"""t10 multi-channel health-baseline training. Shared frozen E1 4-condition Chronos
cache; arms differ ONLY in head input width / masking (isolates the input effect).
  a  both        : x=32 condition lag feats (reproduces E1 joint both)
  b  both_sens   : x=32 + 23 non-response sensor channels x8 (frozen-compliant, no response)
  c  recon       : x=32 + 28 sensors x8; per-target mask of response+proxy group; 5 outputs
  d  both_topk   : x=32 + top-8 degradation-sensitive allowed non-response channels x8
Protocol: 8 epochs, AdamW lr .003 wd .001, BS384, L1, clip1.0, 1200 healthy-val sel(rng42),
seeds 42/123/789, residual e=res-pred*scale (sy-normalized), val+test rows. Claim exclusion.
"""
from feat import *
from chronos.chronos2.layers import Chronos2RotaryEmbedding as Rope
import json
RESP_NAMES=['Wf','T50','T30','Ps30','Nf']
TOPK={'DS02':['P50','P2','P15','P21','W21','P24','P45','W22'],
      'DS04':['SmFan','W21','P21','P15','P50','P24','W25','W31']}
TOPK2={'DS02':['P50','P2','P15','P21','P24','P40','T24','Nc'],
       'DS04':['P15','P21','P50','P24','P2','P40','T24','Nc']}
class Head(nn.Module):
 def __init__(self,xw):
  super().__init__();self.xw=xw
  self.proj=nn.Linear(768,16)
  self.head=nn.Sequential(nn.Linear(64+xw,64),nn.SiLU(),nn.Linear(64,5))
  self.add=nn.Linear(4,768,bias=False);nn.init.zeros_(self.add.weight)
 def raw(self,h,x):
  b=len(x);a=last.layer[0];att=a.self_attention
  h=h.flatten(0,1).float();n=len(h)
  z=a.layer_norm(h)
  def view(y):return y.reshape(n,-1,12,64).transpose(1,2)
  q=att.q(z[:,8:9]);k=view(att.k(z));v=view(att.v(z))
  q=q+self.add(x[:,:4]).repeat_interleave(4,0)[:,None]
  q=view(q)
  cos,sin=att.rope_embed(v,torch.arange(10,device=h.device)[None])
  _,k=Rope.apply_rotary_pos_emb(k,k,cos,sin)
  q,_=Rope.apply_rotary_pos_emb(q,q,cos[:,8:9],sin[:,8:9])
  score=(q.float()@k.float().transpose(-1,-2))
  u=(score.softmax(-1)@v.float()).reshape(n,1,768)
  y=h[:,8:9]+att.o(u)
  y=last.layer[1](y,attention_mask=None)[0];y=last.layer[2](y)
  y=norm(y)[:,0].float()
  return self.head(torch.cat([self.proj(y).reshape(b,-1),x],1))
 def forward(self,h,x):
  a=self.raw(h,x)
  x0=torch.cat([x[:,:4],x[:,4:]*0],1)
  a=a-self.raw(self.constant.expand(len(x),-1,-1,-1),x0)
  return a
M=Chronos2Pipeline.from_pretrained('../models/amazon/chronos-2',device_map='cuda',local_files_only=True).model.eval().requires_grad_(False)
for b in M.encoder.block:b.layer[1].forward=MethodType(fast,b.layer[1])
last=M.encoder.block[-1];norm=M.encoder.final_layer_norm
M.encoder.block=M.encoder.block[:-1];M.encoder.final_layer_norm=nn.Identity()

@torch.no_grad()
def ensure_cache(f):
 dst=Path('/dev/shm')/('mc1224_'+f)
 if dst.exists():return
 x,res,sc,tr,va,te=load(f);order=np.r_[tr,va,te]
 arr=np.memmap(str(dst)+'.tmp',dtype='float16',mode='w+',shape=(len(order)+1,4,10,768))
 for i in range(0,len(order)+1,256):
  z=x[order[i:i+256]]
  if len(z)<256:z=np.concatenate([z,np.zeros((1,4,128),'f')])
  z=torch.tensor(z,device='cuda');gid=torch.arange(len(z),device='cuda').repeat_interleave(4)
  with torch.autocast('cuda',dtype=torch.float16):
   h=M.encode(context=z.flatten(0,1),group_ids=gid,num_output_patches=1)[0].last_hidden_state.half()
  assert torch.isfinite(h).all()
  arr[i:i+len(z)]=h.reshape(len(z),4,10,-1).cpu().numpy()
 arr.flush();del arr
 Path(str(dst)+'.tmp').rename(dst);print(f,'cache ready',flush=True)

def build_x(f,arm):
 x,res,sc,tr,va,te=load(f);order=np.r_[tr,va,te]
 xc=x[order];end=xc[:,:,-1];diff=xc[:,:,[126,125,123,119,111,95,63]]-end[:,:,None]
 Fcond=np.concatenate([end[:,:,None],diff],axis=2).reshape(len(xc),-1).astype('f')  # (N,32)
 F=np.load(f+'.F.npy')[order]  # (N,28,8)
 stats=np.load(f+'.sensor_stats.npz');chan=[str(c) for c in stats['chan']];resp_pos=[int(p) for p in stats['resp_pos']]
 proxy=json.load(open(f+'.proxy.json'))
 if arm=='a':
  X=Fcond; masks=None
 elif arm=='b':
  idx=[i for i in range(28) if i not in resp_pos]
  X=np.concatenate([Fcond,F[:,idx,:].reshape(len(F),-1)],1).astype('f'); masks=None
 elif arm=='d':
  idx=[chan.index(c) for c in TOPK[f]]
  X=np.concatenate([Fcond,F[:,idx,:].reshape(len(F),-1)],1).astype('f'); masks=None
 elif arm=='c':
  X=np.concatenate([Fcond,F.reshape(len(F),-1)],1).astype('f')  # (N,256)
  masks=[]
  for cn in RESP_NAMES:
   mp=[chan.index(nm) for nm in proxy[cn]]
   masks.append(mp)
 elif arm=='b2':
  idx=[i for i in range(14) if i not in resp_pos]  # X_s non-response only (t9: X_v forbidden)
  X=np.concatenate([Fcond,F[:,idx,:].reshape(len(F),-1)],1).astype('f'); masks=None
 elif arm=='d2':
  idx=[chan.index(c) for c in TOPK2[f]]  # X_s non-response top8
  X=np.concatenate([Fcond,F[:,idx,:].reshape(len(F),-1)],1).astype('f'); masks=None
 elif arm=='c2':
  X=np.concatenate([Fcond,F[:,:14,:].reshape(len(F),-1)],1).astype('f')  # W4+X_s14 recon (N,144)
  masks=[]
  for cn in RESP_NAMES:
   mp=[chan.index(nm) for nm in proxy[cn] if chan.index(nm)<14]  # proxy restricted to X_s
   masks.append(mp)
 else:raise ValueError(arm)
 return X,masks,res,sc,tr,va,te,len(x),order

def job(f,seed,arm):
 tag=f+'.'+arm+'_'+str(seed)
 if Path(tag+'.npy').exists():print('skip',tag,flush=True);return
 try:Path(tag+'.claim').touch(exist_ok=False)
 except FileExistsError:print('claimed',tag,flush=True);return
 X,masks,res,sc,tr,va,te,N,order=build_x(f,arm);n=len(tr)
 valid=np.random.default_rng(42).choice(len(va),1200,replace=False)+n
 xw=X.shape[1]
 Xt=torch.tensor(X,device='cuda');Y=torch.tensor((res[order]/sc).astype('f'),device='cuda')
 if arm=='c':
  Xc=[]
  for mp in masks:
   Z=Xt.clone()
   for p in mp:Z[:,32+p*8:32+(p+1)*8]=0
   Xc.append(Z)
 cpu=torch.from_numpy(np.memmap(str(Path('/dev/shm')/('mc1224_'+f)) if (Path('/dev/shm')/('mc1224_'+f)).exists() else Path(f+'.cache4'),mode='c',dtype='float16',shape=(N+1,4,10,768)))
 H=cpu[:n].cuda();V=cpu[valid].cuda();center=cpu[-1:].cuda()
 torch.manual_seed(seed);model=Head(xw).cuda();model.constant=center
 if arm=='a':
  z=Xt[:8].clone();z[:,4:]=0
  assert model(center.expand(8,-1,-1,-1),z).abs().max()<1e-6
 opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.001)
 rng=np.random.default_rng(seed);best=1e9;start=time.time()
 def predict(h,idx):
  if arm!='c':return model(h,Xt[idx])
  outs=[model(h,Xc[c][idx])[:,c] for c in range(5)]
  return torch.stack(outs,1)
 valid_t=torch.tensor(valid,device='cuda')
 for ep in range(8):
  for i in torch.tensor(rng.permutation(n),device='cuda').split(384):
   opt.zero_grad(set_to_none=True)
   loss=(predict(H[i],i)-Y[i]).abs().mean()
   loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
  with torch.no_grad():
   val=float((torch.cat([predict(v,u) for v,u in zip(V.split(300),valid_t.split(300))])-Y[valid]).abs().mean())
  if val<best:best=val;epoch=ep+1;state=copy.deepcopy(model.state_dict())
 model.load_state_dict(state)
 with torch.no_grad():
  preds=[]
  for a in range(n,N,512):
   b=min(a+512,N);ii=torch.arange(a,b,device='cuda')
   preds.append(predict(cpu[a:b].cuda(),ii))
  pred=torch.cat(preds).cpu().numpy()
 e=(res[order[n:]]-pred*sc).astype('f');assert np.isfinite(e).all()
 torch.save(dict(weights=state,epoch=epoch,val=best,arm=arm,xw=xw),tag+'.pt')
 np.save(tag+'.tmp',e);Path(tag+'.tmp.npy').rename(tag+'.npy')
 print(tag,'ep',epoch,'val',round(best,5),'sec',round(time.time()-start,1),flush=True)
if sys.argv[1]=='queue':
 jobs=[(f,arm,seed) for arm in ['c','a','b','d'] for f in ['DS02','DS04'] for seed in [42,123,789]]
 for f,arm,seed in jobs:
  job(f,seed,arm);torch.cuda.empty_cache()
 print('QUEUE_DONE')
elif sys.argv[1]=='queue2':
 jobs=[(f,arm,seed) for arm in ['c2','b2','d2'] for f in ['DS02','DS04'] for seed in [42,123,789]]
 for f,arm,seed in jobs:
  job(f,seed,arm);torch.cuda.empty_cache()
 print('QUEUE2_DONE')
elif sys.argv[1]=='queue3':
 for f in sys.argv[2:]:
  ensure_cache(f)
  for seed in [42,123,789]:
   job(f,seed,'c2');torch.cuda.empty_cache()
  sp=Path('/dev/shm')/('mc1224_'+f)
  if sp.exists():sp.unlink()
  if Path(f+'.cache4').exists():Path(f+'.cache4').unlink()
  print(f,'cache deleted',flush=True)
 print('QUEUE3_DONE')
else:
 f=sys.argv[1];arms=sys.argv[2:]
 for arm in arms:
  for seed in [42,123,789]:
   job(f,seed,arm);torch.cuda.empty_cache()
 print('DONE',f,arms)
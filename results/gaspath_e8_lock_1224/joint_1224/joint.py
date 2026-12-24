from feat import *
from chronos.chronos2.layers import Chronos2RotaryEmbedding as Rope
class Head(nn.Module):
 def __init__(self,mode):
  super().__init__();self.mode=mode
  self.proj=nn.Linear(768,16)
  self.head=nn.Sequential(nn.Linear(96,64),nn.SiLU(),nn.Linear(64,5))
  self.add=nn.Linear(4,768,bias=False);nn.init.zeros_(self.add.weight)
  self.rate=nn.Linear(4,12);nn.init.zeros_(self.rate.weight);nn.init.constant_(self.rate.bias,-3.)
 def raw(self,h,x):
  b=len(x);a=last.layer[0];att=a.self_attention
  h=h.flatten(0,1).float();n=len(h)
  z=a.layer_norm(h)
  def view(y):return y.reshape(n,-1,12,64).transpose(1,2)
  q=att.q(z[:,8:9]);k=view(att.k(z));v=view(att.v(z))
  if self.mode in ['q','both']:q=q+self.add(x[:,:4]).repeat_interleave(4,0)[:,None]
  q=view(q)
  cos,sin=att.rope_embed(v,torch.arange(10,device=h.device)[None])
  _,k=Rope.apply_rotary_pos_emb(k,k,cos,sin)
  q,_=Rope.apply_rotary_pos_emb(q,q,cos[:,8:9],sin[:,8:9])
  score=(q.float()@k.float().transpose(-1,-2))
  if self.mode=='time':
   decay=F.softplus(self.rate(x[:,:4])).repeat_interleave(4,0)
   score=score+decay[:,:,None,None]*x.new_tensor([-7,-6,-5,-4,-3,-2,-1,0,0,0])
  u=(score.softmax(-1)@v.float()).reshape(n,1,768)
  y=h[:,8:9]+att.o(u)
  y=last.layer[1](y,attention_mask=None)[0];y=last.layer[2](y)
  y=norm(y)[:,0].float()
  return self.head(torch.cat([self.proj(y).reshape(b,-1),x],1))
 def forward(self,h,x):
  a=self.raw(h,x)
  if self.mode in ['c','both']:
   x0=torch.cat([x[:,:4],x[:,4:]*0],1)
   a=a-self.raw(self.constant.expand(len(x),-1,-1,-1),x0)
  return a
M=Chronos2Pipeline.from_pretrained('../models/amazon/chronos-2',device_map='cuda',local_files_only=True).model.eval().requires_grad_(False)
for b in M.encoder.block:b.layer[1].forward=MethodType(fast,b.layer[1])
last=M.encoder.block[-1];norm=M.encoder.final_layer_norm
M.encoder.block=M.encoder.block[:-1];M.encoder.final_layer_norm=nn.Identity()

def job(f,seed):
 path=Path('/dev/shm')/('joint1224_'+f)
 while not path.exists():time.sleep(2)
 x,res,sc,tr,va,te=load(f);order=np.r_[tr,va,te];n=len(tr)
 valid=np.random.default_rng(42).choice(len(va),1200,replace=False)+n
 x=x[order];end=x[:,:,-1];diff=x[:,:,[126,125,123,119,111,95,63]]-end[:,:,None]
 X=torch.tensor(np.column_stack([end,diff.reshape(len(x),-1)]),device='cuda')
 Y=torch.tensor((res[order]/sc).astype('f'),device='cuda')
 cpu=torch.from_numpy(np.memmap(path,mode='c',dtype='float16',shape=(len(x)+1,4,10,768)))
 H=cpu[:n].cuda();V=cpu[valid].cuda();center=cpu[-1:].cuda()
 print('start',f,seed,n,flush=True)
 for mode in ['base','q','c','both']:
  tag=f+'.'+mode+'_'+str(seed)
  if Path(tag+'.npy').exists():continue
  torch.manual_seed(seed);model=Head(mode).cuda();model.constant=center
  if mode=='both':
   z=X[:8].clone();z[:,4:]=0
   assert model(center.expand(8,-1,-1,-1),z).abs().max()<1e-6
  opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.001)
  rng=np.random.default_rng(seed);best=1e9;start=time.time()
  for ep in range(8):
   for i in torch.tensor(rng.permutation(n),device='cuda').split(384):
    opt.zero_grad(set_to_none=True)
    loss=(model(H[i],X[i])-Y[i]).abs().mean()
    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
   with torch.no_grad():
    val=float((torch.cat([model(h,u) for h,u in zip(V.split(300),X[valid].split(300))])-Y[valid]).abs().mean())
   if val<best:best=val;epoch=ep+1;state=copy.deepcopy(model.state_dict())
  model.load_state_dict(state)
  with torch.no_grad():
   pred=torch.cat([model(h.cuda(),u) for h,u in zip(cpu[n:-1].split(512),X[n:].split(512))]).cpu().numpy()
  e=(res[order[n:]]-pred*sc).astype('f');assert np.isfinite(e).all()
  torch.save(dict(weights=state,epoch=epoch,val=best),tag+'.pt')
  np.save(tag+'.tmp',e);Path(tag+'.tmp.npy').rename(tag+'.npy')
  print(tag,epoch,best,round(time.time()-start,1))
for f in sys.argv[1:]:
 for seed in [42,123,789]:
  try:Path(f+'.'+str(seed)+'.claim').touch(exist_ok=False)
  except FileExistsError:continue
  job(f,seed);torch.cuda.empty_cache()
print('DONE')

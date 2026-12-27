from common5 import *
import time,fcntl,hashlib,torch
import torch.nn.functional as F
from chronos.chronos2 import Chronos2Model
torch.set_num_threads(1)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_math_sdp(True)
rd=int(sys.argv[1]);assert rd in [0,1]
D=Path('reports/s8_codex'); R=Path('runs/s8_codex');R.mkdir(exist_ok=True)
lock=(R/f'encoder{rd}.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
fn=R/f'layers{rd}.npy'; done=R/f'encoder{rd}.ok'
sig=hashlib.sha256(Path(__file__).read_bytes()+q.tobytes()+x.tobytes()).hexdigest()
check='--check' in sys.argv
if done.exists():
 assert done.read_text()==sig and np.load(fn,mmap_mode='r').shape==(n,3,4,4,32)
 print('completed cache, skip',rd);quit()
torch.manual_seed(20261227)
m=Chronos2Model.from_pretrained('models/chronos-2',local_files_only=True)
if rd:m=Chronos2Model(m.config)
m=m.cuda().eval().requires_grad_(False)
assert len(m.encoder.block)==12
# Identical fixed projection, chosen independently of all inputs/targets.
P=torch.tensor(np.linalg.qr(np.random.default_rng(12873).standard_normal((768,32)))[0],device='cuda',dtype=torch.float32)
@torch.inference_mode()
def encode(j):
 u=x[q[j,None]+np.arange(-63,1)].transpose(0,2,1)
 v=torch.as_tensor(u-u[:,:,-1:],device='cuda',dtype=torch.float32).reshape(-1,64)
 z=m.instance_norm(v)[0]
 times=torch.arange(-64,0,device='cuda').float().expand_as(v)/m.chronos_config.time_encoding_scale
 chunks=torch.cat([a.reshape(-1,4,16) for a in (times,z,torch.ones_like(v))],2)
 b=m.input_patch_embedding(chunks)
 p=torch.arange(4,device='cuda')
 mask=torch.zeros(1,1,4,4,device='cuda').masked_fill((p[None,:]>p[:,None]),torch.finfo(torch.float32).min)
 g=torch.arange(len(j),device='cuda').repeat_interleave(4)
 gm=m.encoder._construct_and_invert_group_time_mask(g,torch.ones(len(b),4,device='cuda'),b.dtype)
 layers=[]
 for num,layer in enumerate(m.encoder.block,1):
  b=layer(b,position_ids=p[None].float(),attention_mask=mask,group_time_mask=gm)[0]
  if num in [3,6,12]:
   h=F.normalize(m.encoder.final_layer_norm(b),dim=-1)
   layers.append((h@P).reshape(len(j),4,4,32).transpose(1,2))
 return torch.stack(layers,1).cpu().numpy(),h[:,-1].reshape(len(j),4,768).cpu().numpy()
ids=np.load(O/'selected.npz')['ids']
sample=np.linspace(0,len(ids)-1,32,dtype=int)
v,out=encode(ids[sample])
previous=np.load(O/f'emb{rd}.npy',mmap_mode='r')[sample]
e0=abs(previous-out).max()
e1=abs(v[0]-encode(ids[sample[:1]])[0][0]).max()
assert e0<2e-4 and e1<2e-4 and np.isfinite(v).all()
print('branch, samples, cache and independence max abs errors',rd,len(v),e0,e1)
pd.DataFrame([[rd,len(v),e0,e1]],columns=['branch','n','cache_max','batch_max']).to_csv(D/f'probe{rd}.csv',index=False)
if check:quit()
assert not fn.exists()
tmp=fn.with_suffix('.partial.npy')
a=np.lib.format.open_memmap(tmp,mode='w+',dtype='float32',shape=(n,3,4,4,32))
start=time.time()
for i in range(0,n,256):
 z,_=encode(I[i:i+256]);assert np.isfinite(z).all()
 a[i:i+len(z)]=z
 if i%10240==0:print(rd,i,n,round(time.time()-start,1))
a.flush();del a;tmp.replace(fn)
done.write_text(sig)
print('COMPLETE',rd,n)

from feat import *
from chronos.chronos2.layers import Chronos2RotaryEmbedding as Rope
M=Chronos2Pipeline.from_pretrained('../models/amazon/chronos-2',device_map='cuda',local_files_only=True).model.eval().requires_grad_(False)
for b in M.encoder.block:b.layer[1].forward=MethodType(fast,b.layer[1])
last=M.encoder.block[-1];norm=M.encoder.final_layer_norm
M.encoder.block=M.encoder.block[:-1];M.encoder.final_layer_norm=nn.Identity()

@torch.no_grad()
def prep(f):
 x,res,sc,tr,va,te=load(f)
 order=np.r_[tr,va,te]
 a=np.load(base/(f+'.npz'))['info']
 assert (a[np.r_[tr,va],3]==1).all()
 assert len(set(a[:,1]))==sum(len(set(a[i,1])) for i in [tr,va,te])
 assert np.array_equal(a[order[len(tr):]],np.load(base/(f+'.meta.npz'))['info'])
 path=Path('/dev/shm')/('joint1224_'+f)
 if path.exists():return
 arr=np.memmap(str(path)+'.tmp',dtype='float16',mode='w+',shape=(len(order)+1,4,10,768))
 for i in range(0,len(order)+1,256):
  z=x[order[i:i+256]]
  if len(z)<256:z=np.concatenate([z,np.zeros((1,4,128),'f')])
  z=torch.tensor(z,device='cuda');gid=torch.arange(len(z),device='cuda').repeat_interleave(4)
  with torch.autocast('cuda',dtype=torch.float16):
   h=M.encode(context=z.flatten(0,1),group_ids=gid,num_output_patches=1)[0].last_hidden_state.half()
  assert torch.isfinite(h).all()
  arr[i:i+len(z)]=h.reshape(len(z),4,10,-1).cpu().numpy()
  if i%51200==0:print(f,i)
 arr.flush();del arr
 Path(str(path)+'.tmp').rename(path);print(f,len(order),'ready')
for f in sys.argv[1:]:prep(f)
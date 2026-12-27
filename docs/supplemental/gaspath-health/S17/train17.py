"""Only new common-response heads, S9 data and feature caches unchanged."""
from three_fit import inputs,emb
from train9 import data,scaled,Net,torch,nn,F
from common9 import *
out=Path('runs/s17_codex')
seeds=[42,123,789]
kinds=['pre','rand1','rand2','rand3','shortOnly','raw']
def tasks():
 for kind in kinds:
  for sd in seeds:
   for target in ['mean','robust']: yield kind,sd,target
class Common(Net):
 def __init__(self,k):
  super().__init__(k)
  del self.heads[2]
 def forward(self,h,z):
  a=torch.cat([h,self.proj(z)],1)
  return torch.cat([l(a) for l in self.heads],1)
def train(rd):
 def gpu(t):return torch.as_tensor(t,device='cuda')
 short,seq=inputs()
 h=gpu(scaled(short,fit))
 cache={k:gpu(emb(i)) for i,k in enumerate(kinds[:4])}
 cache['shortOnly']=torch.zeros_like(cache['pre'])
 cache['raw']=gpu(scaled(seq,fit))
 assert (short[:,[0,4,5,9,13]]==0).all() and (seq[:,::4]==0).all()
 base=hashlib.sha256(Path(__file__).read_bytes()+b''.join((D/f).read_bytes() for f in ['train9.py','common9.py','three_fit.py'])+x.tobytes()+y[q[fit]].tobytes()+q.tobytes()+s.tobytes()+cuts.tobytes()).hexdigest()
 plans={}
 for sd in seeds:
  a,b,diff,scale=data(fit,'direct',sd)
  assert fit[a].all() and fit[b].all() and (tm[a]>tm[b]).all() and (s[a]==s[b]).all()
  delta=(y[q[a],:1]-y[q[b],:1])+(y[q[a],3:]-y[q[b],3:])
  assert np.allclose(delta.mean(-1),diff[:,:,0]*scale[0])
  r=diff[:,:,:3].copy();r[:,:,0]=np.median(delta,-1)/scale[0]
  plans[sd]=(gpu(np.concatenate([a,b],1)),gpu(diff[:,:,:3].astype('f')),gpu(r.astype('f')),scale[:3])
 for num,(kind,sd,t) in enumerate(tasks()):
  if num%2!=rd:continue
  name=f'{kind}_{sd}_{t}';f=out/(name+'.npz')
  lock17=(out/(name+'.lock')).open('a');fcntl.flock(lock17,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if f.exists():
   with np.load(f) as z:assert z['sig']==base and np.array_equal(z['idx'],ev) and f.with_suffix('.pt').exists()
   print('verified',name);continue
  z=cache[kind];j,m,r,scale=plans[sd];d=m if t=='mean' else r
  torch.manual_seed(sd);net=Common(kind).cuda()
  opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01,capturable=True,fused=True)
  it=torch.zeros((),device='cuda',dtype=torch.long)
  def step():
   opt.zero_grad(set_to_none=True)
   ix=j.index_select(0,it.view(1))[0];target=d.index_select(0,it.view(1))[0]
   pred=net(h[ix],z[ix]);pred=pred[:256]-pred[256:]
   err=F.smooth_l1_loss(pred,target,reduction='none',beta=.7)
   loss=(err[:,0]+err[:,1:3].mean(1)).mean()/3
   loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
   opt.step();it.add_(1)
  stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(stream):
   for _ in range(4):step()
  torch.cuda.current_stream().wait_stream(stream)
  graph=torch.cuda.CUDAGraph()
  with torch.cuda.graph(graph):step()
  for _ in range(596):graph.replay()
  assert int(it.item())==600
  with torch.inference_mode():
   v=torch.cat([net(h[ix],z[ix]) for ix in gpu(ev).split(2048)]).cpu().numpy()*scale
  assert np.isfinite(v).all()
  ck=f.with_suffix('.part.pt')
  torch.save(dict(net=net.state_dict(),scale=scale.tolist(),sig=base,job=name),ck);ck.replace(f.with_suffix('.pt'))
  dump(f,pred=v.astype('f'),sig=base,idx=ev)
  print('done',name,sum(p.numel() for p in net.parameters()))
  del graph,net,opt
 print('COMPLETE',rd)
if __name__=='__main__':train(int(sys.argv[1]))

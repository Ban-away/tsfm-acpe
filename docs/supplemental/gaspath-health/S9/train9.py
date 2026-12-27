from common9 import *
import torch,time
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(1)
def inputs():
 now=x[q]
 short=np.column_stack([now,now[:,0]-now[:,1],*(now-x[q-i] for i in [1,5]),now-x[q[:,None]-np.arange(1,6)].mean(1)])
 seq=x[q[:,None]-np.arange(63,-1,-1)]-now[:,None]
 return short,seq.reshape(n,-1)
def close_sum(z):
 return torch.cat((z[:,:3],z[:,3:]-z[:,3:].mean(1,keepdim=True)),1)
class Net(nn.Module):
 def __init__(self,kind):
  super().__init__()
  self.heads=nn.ModuleList(nn.Sequential(nn.Linear(49,48),nn.SiLU(),nn.Linear(48,k)) for k in (1,2,8))
  self.proj=nn.Sequential(nn.Linear(256 if kind=='raw' else 128,32),nn.LayerNorm(32),nn.SiLU())
 def forward(self,h,z):
  a=torch.cat([h,self.proj(z)],1)
  return close_sum(torch.cat([l(a) for l in self.heads],1))
def scaled(b,m):
 return np.clip((b-b[m].mean(0))/np.maximum(b[m].std(0),1e-5),-8,8).astype('f')
def emb(i):
 if i<2:
  assert (prev/f'encoder{i}.ok').read_text()==hashlib.sha256(Path('reports/s8_codex/encode8.py').read_bytes()+q.tobytes()+x.tobytes()).hexdigest()
  z=np.load(prev/f'layers{i}.npy',mmap_mode='r')[:,2,-1].reshape(n,128)
 else:
  assert (R/f'encoder{i}.ok').read_text()==hashlib.sha256((D/'encode9.py').read_bytes()+q.tobytes()+x.tobytes()).hexdigest()
  z=np.load(R/f'layers{i}.npy',mmap_mode='r')
 assert np.isfinite(z).all() and z.shape==(n,128)
 return (z*np.sqrt(768.)).astype('f')
def data(m,stage,sd):
 rng=np.random.default_rng(sd)
 if stage=='short':
  tr=I[m];v=y[q[tr]]-y[q[tr]-5]
  _,ix,cnt=np.unique(s[tr],return_inverse=True,return_counts=True)
  p=1/cnt[ix];p=p/p.sum()
  a=rng.choice(tr,size=(600,256),p=p);b=a
 else:
  pairs=[];values=[]
  for w in ws:
   tr=I[m&(age>=w)]
   _,ix,cnt=np.unique(s[tr],return_inverse=True,return_counts=True)
   p=1/cnt[ix];p=p/p.sum()
   j=rng.choice(tr,size=(600,64),p=p)
   pairs.append((j,j-w));values.append(y[q[tr]]-y[q[tr-w]])
  a,b=[np.concatenate(t,axis=1) for t in zip(*pairs)]
  v=np.vstack(values)
 assert m[a].all() and m[b].all() and (s[a]==s[b]).all()
 scale=np.maximum(np.median(abs(v),0)*1.4826,[.05,1,.1,*([.05]*8)])
 scale[3:]=np.median(scale[3:])
 diff=(y[q[a]]-y[q[a]-5] if stage=='short' else y[q[a]]-y[q[b]])/scale
 return a,b,diff,scale
def run():
 rd=int(sys.argv[1]);guard=lock('train'+str(rd))
 def gpu(t):return torch.as_tensor(t,device='cuda')
 short,seq=inputs()
 cache={k:gpu(emb(i)) for i,k in enumerate(['pre','rand1','rand2','rand3'])}
 signature=hashlib.sha256((D/'common9.py').read_bytes()+Path(__file__).read_bytes()+y[q].tobytes()+s.tobytes()+cuts.tobytes()).hexdigest()
 t0=time.time();old=''
 for idx,job in enumerate(jobs()):
  if idx%2!=rd:continue
  g,stage,k,sd=job
  f=R/(key(job)+'.npz')
  if f.exists():
   assert np.load(f)['sig'].item()==signature and f.with_suffix('.pt').exists()
   continue
  m=groups[g]
  if g!=old:
   h=gpu(scaled(short,m));raw=gpu(scaled(seq,m));old=g
  z=raw if k=='raw' else cache[k]
  a,b,diff,scale=data(m,stage,sd)
  j=gpu(a if stage=='short' else np.concatenate([a,b],1));d=gpu(diff.astype('f'))
  torch.manual_seed(sd);net=Net(k).cuda()
  opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01,capturable=True,fused=True)
  it=torch.zeros((),device='cuda',dtype=torch.long)
  def step():
   opt.zero_grad(set_to_none=True)
   ix=j.index_select(0,it.view(1))[0];target=d.index_select(0,it.view(1))[0]
   pred=net(h[ix],z[ix])
   if stage=='direct':pred=pred[:256]-pred[256:]
   err=F.smooth_l1_loss(pred,target,reduction='none',beta=.7)
   loss=(err[:,0]+err[:,1:3].mean(1)+err[:,3:].mean(1)).mean()/3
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
  assert np.isfinite(v).all() and abs(v[:,3:].sum(1)).max()<1e-3
  ck=f.with_suffix('.part.pt')
  torch.save(dict(net=net.state_dict(),scale=scale.tolist(),sig=signature,job=key(job)),ck);ck.replace(f.with_suffix('.pt'))
  dump(f,pred=v.astype('f'),sig=signature,idx=ev)
  print(key(job),round(time.time()-t0,1),flush=True)
  del graph,net,opt
 print('COMPLETE',rd)
if __name__=='__main__':run()

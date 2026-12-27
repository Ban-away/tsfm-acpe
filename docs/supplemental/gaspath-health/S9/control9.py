"""Matched encoders without trained backbone and with no historical embedding."""
from train9 import *
import train9 as base
out=R/'controls'
out.mkdir(exist_ok=True)
def setting():
 for t in jobs():
  if t[0]!='old' and t[2] in ('pre','rand1'):
   yield (t[0],t[1],('stats' if t[2]=='pre' else 'shortOnly'),t[3])
def summary():
 v=inputs()[1].reshape(n,8,8,4)
 return np.concatenate([v.mean(2),v.std(2),v.min(2),v.max(2)],2).reshape(n,128)
if __name__=='__main__':
 rd=int(sys.argv[1]);guard=lock('ctl'+str(rd))
 stat=summary()
 def gpu(t):return torch.as_tensor(t,device='cuda')
 short=inputs()[0]
 signature=hashlib.sha256((D/'common9.py').read_bytes()+(D/'train9.py').read_bytes()+Path(__file__).read_bytes()+y[q].tobytes()+s.tobytes()+cuts.tobytes()).hexdigest()
 t0=time.time();old=''
 for idx,job in enumerate(setting()):
  if idx%2!=rd:continue
  g,stage,k,sd=job
  f=out/(key(job)+'.npz')
  if f.exists():
   assert np.load(f)['sig'].item()==signature and f.with_suffix('.pt').exists()
   continue
  m=groups[g]
  if g!=old:
   h=gpu(scaled(short,m));st=gpu(scaled(stat,m));zero=torch.zeros_like(st);old=g
  z=st if k=='stats' else zero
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

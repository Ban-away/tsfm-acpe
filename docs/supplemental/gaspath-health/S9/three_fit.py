from train9 import *
from train9 import inputs as inputs4
R=R/'three'
def inputs():
 a,b=inputs4()
 a[:,[0,4,5,9,13]]=0
 b[:,::4]=0
 return a,b
def emb(i):
 assert (R/f'encoder{i}.ok').read_text()==hashlib.sha256((D/'three_encode.py').read_bytes()+q.tobytes()+x.tobytes()).hexdigest()
 z=np.load(R/f'layers{i}.npy',mmap_mode='r')
 assert np.isfinite(z).all() and z.shape==(n,128) and (z[:,:32]==0).all()
 return (z*np.sqrt(768.)).astype('f')
def jobs():
 for g in ['old','all','g0','g1','g2','g3']:
  for stage in ['short','direct']:
   if g=='old' and stage=='direct':continue
   for k in ['pre','rand1','rand2','rand3','raw','shortOnly']:
    for sd in [42,123,789]:yield g,stage,k,sd
def run():
 rd=int(sys.argv[1]);guard=lock('train'+str(rd))
 def gpu(t):return torch.as_tensor(t,device='cuda')
 short,seq=inputs()
 cache={k:gpu(emb(i)) for i,k in enumerate(['pre','rand1','rand2','rand3'])}
 cache['shortOnly']=torch.zeros_like(cache['pre'])
 signature=hashlib.sha256((D/'train9.py').read_bytes()+(D/'common9.py').read_bytes()+Path(__file__).read_bytes()+y[q].tobytes()+s.tobytes()+cuts.tobytes()).hexdigest()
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

from base18 import *
torch.set_num_threads(1)
def gpu(v):return torch.as_tensor(v,device='cuda')
def cache(k,short):
 lock=guard('base_'+k);f=R/f'base_{k}.npz'
 src=Path(__file__).read_bytes().split(b'class Link(')[0]
 h=hashlib.sha256(src+q.tobytes()+x.tobytes()+fit.tobytes())
 for sd in seeds:h.update((S17/f'{k}_{sd}_robust.pt').read_bytes())
 sig=h.hexdigest()
 if f.exists():
  with np.load(f) as d:
   if d['sig']==sig:return
   assert np.array_equal(d['idx'],I)
 h=gpu(scaled(short,fit))
 z=gpu(emb({'pre':0,'rand1':1,'rand2':2,'rand3':3}.get(k,0)))
 if k=='shortOnly':z=torch.zeros_like(z)
 out=[]
 for sd in seeds:
  fn=S17/f'{k}_{sd}_robust.pt'
  p=torch.load(fn,weights_only=True,map_location='cpu')
  net=Common(k);net.load_state_dict(p['net']);net=net.cuda().eval()
  with torch.inference_mode():
   v=torch.cat([net(h[ix],z[ix]) for ix in gpu(I).split(2048)]).cpu().numpy()*p['scale']
  with np.load(fn.with_suffix('.npz')) as prev:
   assert np.array_equal(prev['idx'],ev) and np.allclose(v[ev],prev['pred'],atol=.0004,rtol=1.e-5)
   v[ev]=prev['pred']
  out.append(v)
 if f.exists():
  with np.load(f) as old:assert np.array_equal(old['pred'],np.mean(out,0))
 dump(f,sig=sig,idx=I,pred=np.mean(out,0))
 print('loaded',k)
cols={'speed':[6],'pressure':[7],'mech':[6,7],'linear':[6,7],'free':[6,7],'vane':[8],'fuel':[9],'controls':[8,9],'combined':[6,7,8,9],'raw':[3,4,5,10,11],'boundary':[3,4,5]}
class Link(nn.Module):
 def __init__(self,mode):
  super().__init__();self.mode=mode;d=len(cols[mode]);self.register_buffer("indices",torch.tensor(cols[mode]),persistent=False)
  self.net=nn.Linear(d,1,bias=False) if mode=='linear' else nn.Sequential(nn.Linear(3+d,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))
 def forward(self,v):
  a=v[:,:3];h=v.index_select(1,self.indices)
  if self.mode=='linear':return self.net(h).flatten()
  y=self.net(torch.cat([a,h],1))
  if self.mode=='free':return y.flatten()
  return ((y-self.net(torch.cat([a,-h],1)))*.5).flatten()
def data18(k,examples):
 X=np.vstack([u[1] for u in examples]);Y=np.concatenate([u[2] for u in examples])
 center=np.zeros(X.shape[1]);center[:3]=np.median(X[:,:3],0)
 scale=np.maximum(np.median(abs(X-center),0)*1.4826,1.e-4)
 sy=float(np.median(abs(Y))*1.4826)
 batches={}
 for sd in seeds:
  rng=np.random.default_rng(sd);indices=[];offset=0
  for j,_,_ in examples:
   _,ix,cnt=np.unique(s[j],return_inverse=True,return_counts=True)
   p=1/cnt[ix];p=p/p.sum()
   indices.append(rng.choice(len(j),size=(700,64),p=p)+offset);offset+=len(j)
  batches[sd]=gpu(np.concatenate(indices,1))
 return gpu(np.clip((X-center)/scale,-12,12).astype('f')),gpu((Y/sy).astype('f')),center,scale,sy,batches
def train(rd):
 short,_=inputs()
 for k in (['pre','rand1','rand3'] if rd==0 else ['shortOnly','rand2']):
  cache(k,short)
  plans=pool(k);x0,y0,mid,scale,sy,batches=data18(k,plans)
  for m in (list(cols) if k=='pre' else ['mech']):
   for sd in seeds:
    name=f'{k}_{m}_{sd}';f=R/(name+'.pt');fguard=guard(name)
    sig=hashlib.sha256(Path(__file__).read_bytes()+(D/'base18.py').read_bytes()+x0.cpu().numpy().tobytes()+y0.cpu().numpy().tobytes()+batches[sd].cpu().numpy().tobytes()).hexdigest()
    if f.exists():
     assert torch.load(f,weights_only=True,map_location='cpu')['sig']==sig;continue
    torch.manual_seed(sd);net=Link(m).cuda();j=batches[sd]
    opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.01,capturable=True,fused=True)
    it=torch.zeros((),device='cuda',dtype=torch.long)
    def step():
     opt.zero_grad(set_to_none=True)
     ix=j.index_select(0,it.view(1))[0]
     p=net(x0[ix]);loss=F.smooth_l1_loss(p,y0[ix],beta=.7)
     loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
     opt.step();it.add_(1)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
     for _ in range(4):step()
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):step()
    for _ in range(696):graph.replay()
    assert it.item()==700 and all(torch.isfinite(t).all() for t in net.parameters())
    tmp=f.with_suffix('.partial')
    torch.save(dict(net=net.state_dict(),mid=mid.tolist(),scale=scale.tolist(),sy=sy,sig=sig,name=name),tmp);tmp.replace(f)
    print('done',name)
    del graph,opt,net
 print('COMPLETE',rd)
if __name__=='__main__':train(int(sys.argv[1]))

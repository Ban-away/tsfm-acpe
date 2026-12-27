from encode19 import *
def length(t):return np.maximum(48,((t+31)//16)*16)
def extended(v,i,t,L,kind):
 assert np.all(length(t)==L)
 j=64+t[:,None]+np.arange(1-L,1)
 assert j.min()>=16 and np.all(j<=t[:,None]+64)
 if kind in ['sync','stage']:
  k=j[:,None,:]-np.c_[np.zeros((len(t),6),int),delay(t,kind)][:,:,None]
  z=v[i[:,None,None],k,(np.arange(8)%4)[None,:,None]]
 else:
  z=v[i[:,None],j,:4].transpose(0,2,1)
  z=np.concatenate([z,z],axis=1)
  init=v[i[:,None],j[:,0:1]+np.arange(-16,0),2:4].mean(1)
  from scipy.signal import lfilter
  for c,h in enumerate(([8,6] if kind=='memory' else [32,32])):
   al=.5**(1/h)
   z[:,6+c]=lfilter([1-al],[1,-al],z[:,6+c],axis=1,zi=al*init[:,c,None])[0]
 return z
def extended_light(v,i,t):
 out=np.zeros((len(i),2+6*3))
 for L in np.unique(length(t)):
  m=length(t)==L
  z=extended(v,i[m],t[m],L,'memory')
  base=v[i[m],55:64,:4].mean(1)
  sc=(z[:,0,-1:]-base[:,:1])/200
  out[m,:2]=(z[:,6:,-1]-base[:,2:])/sc
  norm=(z[:,1:4]-base[:,1:4,None])/sc[:,:,None]
  out[m,2:]=np.column_stack([norm@(w/w.sum()) for tau in [2,4,8,16,32,64] for w in [np.exp(np.arange(1-L,1)/tau)]])
 return out
@torch.inference_mode()
def longer(net,x,mode):
 B=len(x);C=4 if mode=='sync' else 8
 L=x.shape[-1];P=L//16
 u=torch.as_tensor(x[:,:C],device='cuda').reshape(B*C,L)
 z=net.instance_norm(u)[0]
 tm=torch.arange(-L,0,device='cuda').float().expand_as(u)/net.chronos_config.time_encoding_scale
 b=net.input_patch_embedding(torch.cat([v.reshape(B*C,P,16) for v in (tm,z,torch.ones_like(u))],2))
 p=torch.arange(P,device='cuda')
 mask=torch.zeros(1,1,P,P,device='cuda').masked_fill((p[None,:]>p[:,None]),-torch.inf)
 gm=torch.full((1,1,C,C),-torch.inf,device='cuda');gm[:,:,:4,:4]=0
 if C==8:
  gm[:,:,4:,4:]=0
  gm[:,:,:2,2:4]=gm[:,:,:2,6:8]=-np.log(2)
 for layer in net.encoder.block:
  b=layer.layer[0](b,position_ids=p[None].float(),attention_mask=mask)[0]
  h=b.reshape(B,C,P,-1).transpose(1,2).reshape(B*P,C,-1)
  g=layer.layer[1]
  h=h+g.self_attention(g.layer_norm(h),mask=gm)[0]
  b=layer.layer[2](h.reshape(B,P,C,-1).transpose(1,2).reshape(B*C,P,-1))
 return F.normalize(net.encoder.final_layer_norm(b[:,-1]),dim=-1).reshape(B,C,768)[:,:4].cpu().numpy()
def task(worker):
 lock=guard('memory'+str(worker));v,a,i,t,_,_=data(96)
 net=Chronos2Model.from_pretrained('models/chronos-2',local_files_only=True)
 cfg=net.config
 for rd in ([0,3] if worker==0 else [1,2]):
  if rd:
   torch.manual_seed([0,42,123,789][rd]);net=Chronos2Model(cfg)
  net=net.cuda().eval().requires_grad_(False)
  for mode in (['sync','stage','memory','slow'] if not rd else ['sync','memory']):
   path=R/f'long{rd}_{mode}.npy'
   if path.exists():
    assert np.load(path,mmap_mode='r').shape==(len(t),4,768);continue
   z=np.full((len(t),4,768),np.nan,dtype='float32')
   for L in np.unique(length(t)):
    ids=np.flatnonzero(length(t)==L)
    raw=extended(v,i[ids],t[ids],L,mode)
    x=(raw-raw[:,:,-1:]).astype(np.float32)
    if L==48 and mode in ['sync','stage']:
     assert np.array_equal(x,clocks(v,i[ids],t[ids],mode))
     z[ids]=np.load(R/f'emb96_{rd}_{mode}.npy',mmap_mode='r')[ids]
    else:
     for step in range(0,len(ids),64):
      z[ids[step:step+64]]=longer(net,x[step:step+64],mode)
    assert np.max(abs(longer(net,x[:1],mode)[0]-z[ids[0]]))<2e-5
   assert np.isfinite(z).all()
   tmp=path.with_suffix('.tmp.npy');np.save(tmp,z);tmp.replace(path)
   print('done',rd,mode,flush=True)
 print('COMPLETE',worker)
if __name__=='__main__':task(int(sys.argv[1]))

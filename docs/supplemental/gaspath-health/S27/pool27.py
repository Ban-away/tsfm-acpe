"""Post-hoc mechanism controls. No retraining or editing of the original heads."""
from fit27 import *
from stress27 import evaluation,effects,scenarios
from transfer27 import records
class Pool(Readout):
 def forward(self,h,x,e,tower):
  ff,ln=tower
  a=self.mixer(ff.layer_norm(h)).tanh()
  d=peers(e)
  amp=torch.log1p(abs(d)/.08)
  V=torch.stack([(d/.15).asinh(),amp,amp.square()/4,(amp>1.).float()],-1)
  # Excluded entries are exactly zero in all four coordinates. Preserve the target latent.
  u=V.sum(2)/7
  c=self.merge(torch.cat([a,u],-1)).tanh()
  raw=self.output(ln(ff(h+self.update(c)))).squeeze(-1)
  return .10*torch.exp(-.4+3.1*torch.tanh(raw/3.1))
def main(card):
 name=['uniform','constant'][card];guard=lock(name)
 root=R/'pool';root.mkdir(exist_ok=True)
 key=sig(__file__,D/'fit27.py',D/'transfer27.py',D/'stress27.py',O/'short.npz')
 dst=root/(name+'.npz')
 if dst.exists():
  assert np.load(dst)['sig']==key;print('cached',name);return
 net=model();tower=nn.Sequential(net.encoder.block[-1].layer[2],net.encoder.final_layer_norm)
 tower.requires_grad_(False).eval()
 a,e,H,X,_=load27();j,idx,c,b,q=evaluation()
 ix=idx[b]
 means=H.view(-1,2,8,768)[a['f']==0].mean((0,2),keepdim=True)
 def context(h):
  return h if name=='uniform' else means.expand_as(h.view(-1,2,8,768)).reshape(-1,8,768)
 H=context(H)
 members=[]
 for seed in seeds:
  torch.manual_seed(seed)
  m=Pool('inside').cuda();path=root/(name+str(seed)+'.pt')
  assert sum(p.numel() for p in m.parameters())==22525
  if path.exists():
   z=torch.load(path,weights_only=True,map_location='cpu')
   assert z['signature']==key;m.load_state_dict(z['weights'])
  else:
   opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01)
   for step,k in enumerate(batches(a['g'],a['f'],seed)):
    out=m(H[k],None,e[k],tower)
    loss=(out.log()+abs(e[k])/out).mean()
    opt.zero_grad(set_to_none=True);loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
    opt.step()
   assert torch.isfinite(loss)
   tmp=path.with_suffix('.tmp');torch.save({'signature':key,'weights':m.state_dict()},tmp);tmp.replace(path)
   print(name,seed,float(loss.detach()),flush=True)
  members.append(m.eval())
 inc=ten(effects(next(scenarios())[1]))
 @torch.inference_mode()
 def infer(h,r,ii):
  result=[]
  for u in torch.as_tensor(ii,device='cuda').split(160):
   pos=(u[:,None]*2+torch.arange(2,device='cuda')).flatten()
   v=torch.cat([r[pos][None],r[pos][None]+inc[:,None].expand(-1,len(u),-1,-1).reshape(16,-1,8)])
   y=h[pos].repeat(17,1,1)
   z=torch.stack([m(y,None,v.flatten(0,1),tower) for m in members]).mean(0)
   result.append(z.view(17,len(u),2,8))
  res=torch.cat(result,1).cpu().numpy()
  assert np.isfinite(res).all() and res.min()>0
  err=max(abs(res[k+1,:,:,k%8]-res[0,:,:,k%8]).max() for k in range(16))
  assert err<.0002
  return res,err
 with torch.no_grad():
  cal=torch.cat([torch.stack([m(H[u],None,e[u],tower) for m in members]).mean(0) for u in torch.as_tensor(idx[c],device='cuda').split(512) for u in [(u[:,None]*2+torch.arange(2,device='cuda')).flatten()]]).reshape(-1,2,8).cpu().numpy()
 late,e1=infer(H,e,ix)
 a,x,v,_,_=records();t=a['t'][v]
 raw=ten((x['y']-x['power'])[v][:,[1,5],3:]).flatten(0,1)
 hidden=torch.empty((len(t),2,8,768),device='cuda')
 for h,k in enumerate([2,6]):
  for r in range(2):
   z=np.load(R/f'transfer{k}_{r}.npz');assert np.array_equal(t[r::2],z['t'])
   hidden[r::2,h]=ten(z['hidden'])
 grid,e2=infer(context(hidden.flatten(0,1)),raw,np.arange(len(t)))
 save(dst,sig=key,cal=cal,late=late,grid=grid,t=t,ix=ix,eps=max(e1,e2))
 print('COMPLETE',name,e1,e2)
if __name__=='__main__':main(int(sys.argv[1]))

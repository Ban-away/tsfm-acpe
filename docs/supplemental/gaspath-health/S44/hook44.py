"""Use original Chronos-2 forward and inject inputs on the real FFN, independent of the cache path."""
from train44 import *
@torch.no_grad()
def run(card):
 guard=lock('hook'+str(card));net=net21(card);ff=net.encoder.block[-1].layer[2]
 d=data();B=dict(np.load(R/'basis.npz'))
 # Fixed sample spread over all five phases, covering active and inactive.
 ids=np.array([np.flatnonzero((d['p']==p)&(d['hi']==active))[0] for p in range(5) for active in [0,1]])
 x=tensor(d['x'][ids]).transpose(1,2).contiguous()
 n=len(ids);ctx=x[:,:,:320].reshape(-1,320);f=x[:,:,320:].clone()
 f[:,1:]=torch.nan
 def call():
  return net(context=ctx,group_ids=torch.arange(n,device='cuda').repeat_interleave(4),future_covariates=f.reshape(-1,96),num_output_patches=6)
 got=[]
 def get(layer,args,output):got.extend([args[0].clone(),output.clone()])
 hook=ff.register_forward_hook(get);call();hook.remove()
 def unpack(z):return z.reshape(n,4,27,-1)[:,1:,21:].transpose(1,2)
 h=unpack(got[0]);hn=unpack(got[1])
 old=tensor(np.load(R/f'pre{card}.npy',mmap_mode='r')[d['inv'][ids]])
 diff=(old-h).abs().max().item()
 rows=[]
 for method in (['random','random_out'] if card else ['internal','outside','shared','reset','instant','bare']):
  key=basis(method)
  for s in SEEDS:
   name=method+'_'+str(s);model=Bridge().cuda()
   model.load_state_dict(torch.load(R/(name+'.pt'),map_location='cpu',weights_only=True))
   c=tensor(B['context'][ids]);m=tensor(B[key][ids]);k=tensor(B['k_'+key])
   pred,v,q,z=model(h,c,m,k,ff,method,True)
   pre=method not in ['random_out','outside','bare']
   if pre:
    def add(layer,args):
     u=args[0].clone();unpack(u).add_(v)
     return (u,)
    got.clear();a=ff.register_forward_pre_hook(add);b=ff.register_forward_hook(get)
    call();a.remove();b.remove()
    delta=unpack(got[-1])-hn
   else:delta=v
   unit=rms(h) if method!='bare' else 1.
   direct=k*z[...,0]+model.origin(q).squeeze(-1)+model.read(delta/unit).squeeze(-1)
   err=(direct-pred).abs().max().item()
   y=np.load(R/(name+'.npz'))['pred'][ids]
   dev=np.max(abs(y-direct.cpu().numpy()*B['scale']),axis=(0,1))
   print(name,diff,err,*dev)
   assert diff<.003 and err<.002 and max(dev)<.01
   rows.append([method,s,len(ids),int(pre),diff,err,*dev])
 write('direct'+str(card),rows,'method seed windows injected cache direct speed pressure temperature')
 print('done')
if __name__=='__main__':run(int(sys.argv[1]))

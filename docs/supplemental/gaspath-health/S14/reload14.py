from train14 import *
from shared14 import Shared,local
@torch.inference_mode()
def run():
 w,y,c,l,f,s,g=load()
 ii=np.array([np.where(f==j)[0][0] for j in range(5)])
 full=w[ii].copy();xs=prepare(full)
 full[:,128:,10:]+=123
 assert np.array_equal(xs,prepare(full),equal_nan=True)
 m=model()
 att=m.encoder.block[-1].layer[1].self_attention
 att.q=Adapter(att.q);att.v=Adapter(att.v)
 log=[]
 for kind in ['lora','gru','tcn','sgru','stcn']:
  for seed in [42,123,789]:
   name=kind+str(seed)
   state=torch.load(R/(name+'.pt'),weights_only=True,map_location='cuda')
   assert all(torch.isfinite(z).all() for z in state.values())
   out=np.load(R/(name+'.npz'))['out'][ii]
   if kind=='lora':
    assert set(state)=={n for n,p in att.named_parameters() if p.requires_grad}
    att.load_state_dict(state,strict=False)
   else:
    net=(Shared(kind) if kind.startswith('s') else Net(kind)).cuda().eval()
    net.load_state_dict(state)
   err=0
   for j in [1,4,8]:
    h=full.copy();h[:,128+j*16:]=0
    z=prepare(h)
    if kind=='lora':
     def t(v):return gpu(v.transpose(0,2,1)).reshape(-1,v.shape[1])
     raw=m(context=t(z[:,:128]),future_covariates=t(z[:,128:128+j*16]),num_output_patches=j,group_ids=torch.arange(len(h),device='cuda').repeat_interleave(12)).quantile_preds
     v=raw[:,list(m.chronos_config.quantiles).index(.5),-16:].mean(1).reshape(len(h),12)
     pred=v[:,3:4]+v[:,4:]-v[:,4:].mean(1,keepdim=True)
    else:
     n=len(h);u=np.nan_to_num(z/np.array([100,30,10,1]+[.35]*8),nan=0.)
     if kind.startswith('s'):
      x=np.stack([u[:,:,[0,1,2,3,k]] for k in range(3,12)],1)
      a=gpu(np.concatenate([x.reshape(n,9,16,80),np.broadcast_to((np.arange(16)>=8)[None,None,:,None],(n,9,16,1)),np.broadcast_to((np.arange(9)==0)[None,:,None,None],(n,9,16,1))],3))
      pred=net(a,gpu(local(h,'power',8)))[:,j-1]
     else:
      a=gpu(np.concatenate([u.reshape(n,16,192),np.broadcast_to((np.arange(16)>=8)[None,:,None],(n,16,1))],2))
      pred=net(a)[:,j-1]
    err=max(err,abs(pred.cpu().numpy()-out[:,j-1]).max())
   assert err<.002,(name,err)
   log.append([name,len(h)*3,err])
 print(log)
 pd.DataFrame(log,columns='model comparisons max_error'.split()).to_csv(D/'reload.csv',index=False)
if __name__=='__main__':run()

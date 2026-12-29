"""Compute T on the unmodified history. No access to any response after the cutoff."""
import sys,time
from common49 import *
import learner47  # Use the original deterministic execution settings.
from encode21 import torch,net21
from base21 import seeds as original_seeds

def frozen(index):
 assert list(seeds)==original_seeds
 m=net21(index);med=list(m.chronos_config.quantiles).index(.5);assert med==10
 tm={n:torch.arange(n,device='cuda')[None].float() for n in [51,11]}
 tg=torch.zeros(1,1,1,1,device='cuda')
 def execute(x,k,mode):
  if mode in ("native_T","native_G"):
   g=1 if mode=="native_T" else 3
   ids=torch.arange(len(x)//g,device=x.device).repeat_interleave(g)
   y=m(context=x,group_ids=ids,num_output_patches=k).quantile_preds[:,med]
   return blocks(y,k)
  assert mode=="T"
  a,_,ls=m._prepare_patched_context(x,None)
  f=m._prepare_patched_future(None,None,ls,k,len(x))[0]
  z=m.shared(torch.full((len(x),1),m.config.reg_token_id,dtype=torch.long,device='cuda'))
  h=torch.cat([m.input_patch_embedding(a),z,m.input_patch_embedding(f)],1)
  n,l,dim=h.shape;mask=torch.zeros(1,1,1,l,device='cuda')
  for block in m.encoder.block:
   op,ga,ff=block.layer
   b=op(h,position_ids=tm[l],attention_mask=mask)[0]
   u=ga.layer_norm(b).reshape(n*l,1,dim)
   v=ga.self_attention(u,mask=tg)[0]
   h=ff(b+v.reshape_as(b))
  y=m.output_patch_embedding(m.encoder.final_layer_norm(h[:,-k:])).reshape(-1,k,21,16)[:,:,med].reshape(-1,k*16)
  p=m.instance_norm.inverse(y,ls)
  return blocks(p,k)
 def blocks(p,k):
  return p.repeat_interleave(30//k,dim=1).reshape(-1,3,30,16).mean(-1).transpose(1,2)
 def predict(u,mode="T"):
  x=torch.as_tensor(u,device='cuda').transpose(1,2).reshape(-1,320)
  return torch.stack([execute(x,30,mode),execute(x.reshape(-1,64,5).mean(2),6,mode)]).cpu().numpy()
 return predict


def run(tag,i,key,h):
    if runfile(tag,key).exists():
        get(tag,key,i)
        print("reused",tag,key,flush=True)
        return
    f=frozen(changed.index(key))
    j=np.unique(np.r_[np.arange(0,len(h),1000),len(h)-1])
    assert len(j)==19
    # Check both group assignments against native group_ids, using only cached G for scoring.
    test=h[j]
    ref=f(test,"native_G")
    olderr=float(abs(ref-baseline(tag,key,i[j])).max())
    single=f(test,"native_T")
    local=f(test)
    referr=float(abs(local-single).max())
    assert max(olderr,referr)<.003,(key,olderr,referr)
    cross=0.
    for ch in range(3):
        other=np.roll(test,1,axis=0)
        other[:,:,ch]=test[:,:,ch]
        cross=max(cross,float(abs(f(other)[:,:,:,ch]-local[:,:,:,ch]).max()))
    assert cross==0.,cross
    batch=128
    tic=time.monotonic()
    y=np.empty((2,len(h),30,3),dtype="f")
    for k in range(0,len(h),batch):
        y[:,k:k+batch]=f(h[k:k+batch])
        if k%(batch*64)==0:print(tag,key,k,len(h),round(time.monotonic()-tic,1),flush=True)
    batcherr=float(abs(y[:,j]-single).max())
    assert batcherr<.003,(tag,key,batcherr)
    save(tag,key,i,y,[len(j),olderr,referr,cross,batcherr])
    print("OK",tag,key,olderr,referr,cross,batcherr,round(time.monotonic()-tic,1),flush=True)

@torch.inference_mode()
def main(card):
    assert card in (0,1)
    guard=worker_lock(card)
    ready()
    tag=tags[card]
    d=old.sample(tag)
    i=select(d,tag)
    h=inputs(d,i)
    assert h.shape==(len(i),320,3) and np.isfinite(h).all()
    del d
    for name in changed:run(tag,i,name,h)
    print("FINISHED",tag,flush=True)
if __name__=="__main__":main(int(sys.argv[1]))

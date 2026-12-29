"""One changed input. Frozen median head as in random47; no labels passed to any network."""
import sys,time
from common48 import *
import learner47 as learned
from encode21 import torch,net21
from base21 import seeds as original_seeds

def frozen(index):
 assert list(seeds)==original_seeds
 m=net21(index);med=list(m.chronos_config.quantiles).index(.5);assert med==10
 tm={n:torch.arange(n,device='cuda')[None].float() for n in [51,11]}
 tg=torch.zeros(1,1,3,3,device='cuda')
 def execute(x,k,test=False):
  a,_,ls=m._prepare_patched_context(x,None)
  f=m._prepare_patched_future(None,None,ls,k,len(x))[0]
  z=m.shared(torch.full((len(x),1),m.config.reg_token_id,dtype=torch.long,device='cuda'))
  h=torch.cat([m.input_patch_embedding(a),z,m.input_patch_embedding(f)],1)
  n,l,dim=h.shape;mask=torch.zeros(1,1,1,l,device='cuda')
  for block in m.encoder.block:
   op,ga,ff=block.layer
   b=op(h,position_ids=tm[l],attention_mask=mask)[0]
   u=ga.layer_norm(b).reshape(n//3,3,l,dim).transpose(1,2).reshape(-1,3,dim)
   v=ga.self_attention(u,mask=tg)[0].reshape(n//3,l,3,dim).transpose(1,2)
   h=ff(b+v.reshape_as(b))
  y=m.output_patch_embedding(m.encoder.final_layer_norm(h[:,-k:])).reshape(-1,k,21,16)[:,:,med].reshape(-1,k*16)
  p=m.instance_norm.inverse(y,ls)
  if test:
   ref=m(context=x,group_ids=torch.arange(n//3,device='cuda').repeat_interleave(3),num_output_patches=k)
   assert torch.allclose(p,ref.quantile_preds[:,med],atol=.001,rtol=1.e-4)
  return p.repeat_interleave(30//k,dim=1).reshape(n//3,3,30,16).mean(-1).transpose(1,2)
 def predict(u,test=False):
  x=torch.as_tensor(u,device='cuda').transpose(1,2).reshape(-1,320)
  return torch.stack([execute(x,30,test),execute(x.reshape(-1,64,5).mean(2),6,test)]).cpu().numpy()
 return predict

def trained(kind,seed):
    obj=torch.load(old.R/f"{kind}{seed}_fold4.pt",map_location="cpu",weights_only=True)
    assert obj["source"]==old.sig(learned.__file__,old.D/"protocol.md")
    model=learned.Two(learned.TCN if kind=="tcn" else learned.GRU).cuda().eval()
    model.load_state_dict(obj["state"],strict=True)
    return lambda x,test=False:learned.predict(model,x)

def audit(h,k):
    assert np.array_equal(flip(k),h) and np.array_equal(h[:,160:],k[:,160:])
    assert np.isfinite(h).all() and h.shape[1:]==(320,3)
    for w in (16,32,64,128):
        assert np.array_equal(h[:,-w:],k[:,-w:])
    blocks=h.reshape(-1,4,16,5,3).mean(axis=3)
    assert np.array_equal(blocks[:,[1,0,2,3]],k.reshape(-1,4,16,5,3).mean(axis=3))
    m1,m2=h.mean(1,dtype="d"),k.mean(1,dtype="d")
    v1,v2=h.var(1,dtype="d"),k.var(1,dtype="d")
    assert np.allclose(m1,m2,rtol=1e-11,atol=1e-11) and np.allclose(v1,v2,rtol=1e-11,atol=1e-11)
    return (np.any(h!=k,axis=(1,2)).sum(),abs(m1-m2).max(),abs(v1-v2).max())

def compute(tag,key,i,h,k,steps,make,batch):
    if runfile(tag,key).is_file():
        get(tag,key,i)
        print("verified cache",tag,key,flush=True)
        return
    predict=make()
    ref=baseline(tag,key,i)
    j=np.unique(np.r_[np.arange(0,len(i),1000),len(i)-1])
    gap=np.max(abs(predict(h[j],True)-ref[:,j]))
    assert gap<.003,(key,gap)
    probe=predict(k[j],True)
    solo=np.max(abs(predict(k[j[:1]])-probe[:,:1]))
    assert solo<.003,(key,solo)
    out=np.empty_like(ref)
    tic=time.monotonic()
    for b in range(0,len(i),batch):
        out[:,b:b+batch]=predict(k[b:b+batch])
        if b%(batch*64)==0:print(tag,key,b,len(i),round(time.monotonic()-tic,1),flush=True)
    err=np.max(abs(probe-out[:,j]))
    assert err<.003,(key,err)
    save(tag,key,i,out,[*steps,len(j),gap,solo,err])
    print("ok",tag,key,"original",gap,"batch",err,round(time.monotonic()-tic,1),flush=True)

@torch.inference_mode()
def main(card):
    assert card in (0,1)
    guard=worker_lock(card)
    ready()
    tag=tags[card]
    d=old.sample(tag)
    i=select(d,tag)
    if tag=="original":
        assert set(d["g"][d["p"]<2]).isdisjoint(d["g"][i]) and np.all(d["folds"][i]==4)
    h=inputs(d,i)
    k=flip(h)
    steps=audit(h,k)
    del d
    for idx,key in enumerate(keys[:4]):
        compute(tag,key,i,h,k,steps,lambda:frozen(idx),96)
    for kind in ("tcn","gru"):
        for seed in seeds:
            compute(tag,kind+str(seed),i,h,k,steps,lambda:trained(kind,seed),256)
    print("FINISHED",tag,flush=True)

if __name__=="__main__":main(int(sys.argv[1]))

"""Cross-phase thermal query in Chronos-2. No temperature response values enter the network."""
from base32 import *
from encode21 import net21,torch
def split(v,m):
 return v.reshape(len(v),-1,m.n_heads,m.kv_proj_dim).transpose(1,2)
def rearrange(x):
 return x.reshape(-1,4,10,768).transpose(1,2).reshape(-1,4,768)
def join(x):
 return x.reshape(-1,10,4,768).transpose(1,2).reshape(-1,10,768)
def attention(g,u,lags):
 # u: batch x phase x channel x width. The only query is the most recent thermal token.
 B=len(u);m=g.self_attention
 query=u[:,0,3:]
 kv=torch.cat([u[:,k,:3] for k in lags]+[query],1)
 Q=split(m.q(query),m);K=split(m.k(kv),m);V=split(m.v(kv),m)
 score=Q@K.transpose(-1,-2)
 score[:,:,:,:-1]-=np.log(len(lags))
 val=score.softmax(-1)@V
 return m.o(val.transpose(1,2).reshape(B,1,-1))
@torch.no_grad()
def embed(m,X,sd,check=False):
 B=len(X);N=10
 x=torch.as_tensor(X/sd,device='cuda',dtype=torch.float32).transpose(1,2)
 # full nonoverlap patches in each phase. Missing leading seconds and thermal targets masked.
 mask=torch.ones_like(x);mask[:,3,64:]=0
 phases=[0,8,24]
 def shift(x,k):
  return torch.nn.functional.pad(x[:,:,:160-k],(k,0))
 a=torch.stack([shift(x,k) for k in phases],1)
 b=torch.stack([shift(mask,k) for k in phases],1)
 t=(torch.arange(-160,0,dtype=x.dtype,device=x.device)/m.chronos_config.time_encoding_scale).expand_as(a)
 h=m.input_patch_embedding(torch.cat([v.reshape(-1,N,16) for v in (t,a*b,b)],2))
 idx=torch.arange(N,device='cuda');tm=torch.zeros(1,1,N,N,device='cuda').masked_fill((idx[None,:]>idx[:,None]),-torch.inf)
 gm=torch.zeros(1,1,4,4,device='cuda')
 result={};errors=[]
 for j,layer in enumerate(m.encoder.block,1):
  h=layer.layer[0](h,position_ids=idx[None].float(),attention_mask=tm)[0]
  r=rearrange(h);g=layer.layer[1];u=g.layer_norm(r)
  add=g.self_attention(u,mask=gm)[0]
  if j in (6,12):
   last=lambda v:v.reshape(B,3,N,4,768)[:,:,-1]
   v=last(u);base=last(r)[:,0,3:]
   for key,lags in [('sync',[0]),('delay',[1]),('bank',[0,1,2]),('late',[2])]:
    inc=attention(g,v,lags)
    if check and key=='sync':errors.append(float((inc-last(add)[:,0,3:]).abs().max()))
    z=layer.layer[2](base+inc)
    result[key+str(j)]=m.encoder.final_layer_norm(z)[:,0]
  if j<12:h=layer.layer[2](join(r+add))
 return result,errors
def main(card):
 hold=lock('op'+str(card));d=data();x=d['x'];sd=d['sd'];rows=[]
 m=net21(card)
 key=sig(__file__,R/'input.npz',D/'plan.md')
 path=R/f'op{card}.npz'
 if path.exists():
  assert str(np.load(path)['signature'])==key;print('cached');return
 a=x[:8];y,errors=embed(m,a,sd,True)
 single,_=embed(m,a[:1],sd)
 bad=a.copy();bad[:,64:,3]+=100
 pert,_=embed(m,bad,sd)
 for k,v in y.items():
  err=float((single[k]-v[:1]).abs().max());leak=float((pert[k]-v).abs().max())
  rows.append([card,k,len(x),max(errors),err,leak])
  assert max(errors+[err,leak])<.001,rows
 Z={k:np.empty((len(x),768),'f') for k in y}
 for i in range(0,len(x),96):
  out,_=embed(m,x[i:i+96],sd)
  for k,v in out.items():Z[k][i:i+96]=v.cpu().numpy()
  if i%4800==0:print(i,flush=True)
 assert all(np.isfinite(v).all() for v in Z.values())
 save('op'+str(card),**Z,signature=key)
 write('gpu'+str(card),rows,'random method windows native_diff isolation leakage')
 print('complete',card)
if __name__=='__main__':main(int(sys.argv[1]))

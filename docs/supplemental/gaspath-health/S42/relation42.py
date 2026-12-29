"""Translation-equivariant interventions using forecast-token differences, with shared controls."""
from train42 import *
class Bridge(nn.Module):
 def __init__(self,mode):
  super().__init__();self.mode=mode
  self.q=nn.Linear(768,24)
  self.role=nn.Parameter(torch.randn(1,3,1,24)*.1)
  self.horizon=nn.Parameter(torch.randn(1,1,3,24)*.1)
  self.attention=nn.Sequential(nn.Linear(48,16),nn.Tanh(),nn.Linear(16,1,bias=False))
  self.mix=nn.Sequential(nn.Linear(48,24),nn.SiLU(),nn.Linear(24,768,bias=False))
  nn.init.zeros_(self.mix[-1].weight)
 def forward(self,m,z,u,s,weights=False):
  rms=z.square().mean(-1,keepdim=True).sqrt().clamp_min(1.e-9)
  x=torch.tanh(self.q(z/rms)+(0 if self.mode=='shared' else self.role+self.horizon))
  diff=torch.stack([torch.roll(x,j,1)-x for j in [-1,1]],-2)
  a=self.attention(torch.cat([x.unsqueeze(-2).expand_as(diff),diff],-1)).softmax(-2)
  if self.mode=='uniform':a=torch.ones_like(a)/2
  if self.mode in ['self','postself','shared']:a=torch.zeros_like(a)
  msg=(a*diff).sum(-2)
  dz=self.mix(torch.cat([x,msg],-1))*rms
  ff=m.encoder.block[-1].layer[2]
  h=ff(z)+dz if self.mode in ['post','postself'] else ff(z+dz)
  y=unpack(points(m,m.encoder.final_layer_norm(h),u,s))
  if weights:return y,a[...,0,0]
  return y
def independent(d,net):
 fn=R/'independent.npz'
 if fn.exists():return
 x=d['x'];base=np.load(R/'cache0.npz')['independent']
 out=np.empty((len(x),3,3,768),np.float32);mx=0.
 with torch.no_grad():
  for i in range(0,len(x),40):
   j=slice(i,i+40);h,u,s,y=run(net,x[j],False)
   mx=max(mx,float(np.max(abs(unpack(y).cpu().numpy()-base[j]))))
   out[j]=h.cpu().numpy()
 assert mx<.001;save('independent',z=out,err=mx)
def arrays(d,net,kind):
 c=np.load(R/f"cache{int(kind=='random')}.npz")
 if kind=='single':
  independent(d,net);z=np.load(R/'independent.npz')['z']
 else:z=c['z']
 t=lambda a: torch.as_tensor(a,device='cuda',dtype=torch.float32)
 return [t(z),t(c['loc']),t(c['scale'])],t(c['independent' if kind=='single' else 'median'])
def train(d,kind,names):
 net=net21(int(kind=='random'));args,old=arrays(d,net,kind)
 r=d['g'];w=torch.tensor(1/np.bincount(r)[r],device='cuda',dtype=torch.float32)
 Y=torch.tensor(d['y'],device='cuda',dtype=torch.float32)
 T=np.flatnonzero(d['p']==0);C=np.flatnonzero(d['p']==1);F=np.flatnonzero(d['p']==2)
 scale=torch.tensor(np.median(d['x'][T].std(1),0),device='cuda',dtype=torch.float32)
 for seed in seeds:
  for mode in names:
   key=f'{kind}_{mode}_{seed}';file=R/f'rel_{key}.npz'
   if file.exists():continue
   torch.manual_seed(seed);net2=Bridge(mode).cuda();rng=np.random.default_rng(seed)
   opt=torch.optim.AdamW(net2.parameters(),lr=.0015,weight_decay=.01)
   def forward(j,wt=False):return net2(net,*(a[j] for a in args),weights=wt)
   def cost(j):return (((forward(j)-Y[j]).abs()/scale).mean((1,2))*w[j]).sum()
   with torch.no_grad():err=float(abs(forward(T[:48])-old[T[:48]]).max());assert err<.001
   best=np.inf;rows=[]
   for e in range(1,13):
    indices=rng.permutation(T)
    for l in range(0,len(T),192):
     j=indices[l:l+192]
     loss=cost(j)*(len(T)/(28*len(j)))
     opt.zero_grad(set_to_none=True);loss.backward()
     nn.utils.clip_grad_norm_(net2.parameters(),1.,error_if_nonfinite=True);opt.step()
    if e in steps:
     with torch.no_grad():v=float(sum(cost(j) for j in np.array_split(C,32))/17)
     rows.append([e,v,0])
     if v<best:
      best=v;ep=e;params={k:x.clone() for k,x in net2.state_dict().items()}
   net2.load_state_dict(params);rows[steps.index(ep)][2]=1
   with torch.no_grad():
    p,q=zip(*(forward(j,True) for j in np.array_split(np.arange(len(Y)),150)))
    out=torch.cat(p);edge=torch.cat(q).cpu().numpy()
    assert torch.isfinite(out).all()
    assert abs(float((((out[C]-Y[C]).abs()/scale).mean((1,2))*w[C]).sum()/17)-best)<1e-5
    E=mean(edge[F],r[F]).mean(0)
   torch.save(net2.state_dict(),R/f'rel_{key}.pt')
   save('rel_'+key,y=out.cpu().numpy(),weights=E,train=np.asarray(rows),err=err)
   print(key,ep,best,flush=True)
def main(card):
 assert torch.cuda.device_count()==1
 lock=guard(f'relation{card}');d=data()
 if card==0:train(d,'pre',['link','self','post','uniform'])
 else:
  train(d,'random',['link','self'])
  torch.cuda.empty_cache()
  train(d,'single',['link','self'])
 print('done')
if __name__=='__main__':main(int(sys.argv[1]))

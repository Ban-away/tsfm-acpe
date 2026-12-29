"""Read forecast token overlaps and add a signed relaxation basis around a fixed level."""
from branch43 import *
JOBS=(['pre','flat','static','no_fcast'],['after','reverse','no_u','no_model'])
HOURS=[1,3,6]
def kernel(mode):
 tau=np.array([10.,60.,120.,240.,480.])
 if mode=='reverse':tau=tau[::-1]
 T=np.array([[10*(6*(h-1)+j) for j in range(1,7)] for h in HOURS])
 K=(1-np.exp(-T[:,:,None]/tau)).mean(1)
 return np.ones_like(K) if mode=='flat' else K
def overlap():
 return np.array([[max(0,min(6*h,16*(k+1))-max(6*h-6,16*k))/6 for k in range(3)] for h in HOURS])
def pooled(z):
 out=torch.einsum('hk,njkd->njhd',cuda(overlap()),z)
 return out/out.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-9)
class Head(nn.Module):
 def __init__(self,k):
  super().__init__();self.mode=k
  self.W=nn.Linear(30 if k=='no_model' else 768,24)
  self.channel=weight((1,3,1,24));self.hour=weight((1,1,3,24))
  self.bank=nn.Linear(24,31);nn.init.zeros_(self.bank.weight);nn.init.zeros_(self.bank.bias)
  self.level=nn.Parameter(torch.zeros((1,3,3)))
  self.register_buffer('k',torch.as_tensor(kernel(k),dtype=torch.float32))
 def forward(self,z,v,orig,a,s,detail=False):
  if self.mode=='static':q=torch.zeros_like(self.channel)
  elif self.mode=='no_model':q=self.W(v.flatten(1))[:,None,None]
  else:q=self.W(z)
  if self.mode=='no_u':v=torch.cat([v[:,:,:3],v[:,:,3:]*0],2)
  code=torch.tanh(q+self.channel+self.hour)
  r=self.bank(code)
  gain=torch.sigmoid(self.level+r[...,0]).transpose(1,2)
  if self.mode in ['no_model','no_fcast']:gain=torch.zeros_like(gain)
  coeff=r[...,1:].unflatten(-1,(5,6))
  basis=(coeff*v[:,None,None,:,:]).sum(-1)
  delta=(basis*self.k).mean(-1).transpose(1,2)*s
  y=a+gain*(orig-a)+delta
  return (y,gain,delta) if detail else y
@torch.no_grad()
def prepare(card,d):
 k=R/f'pooled{card}.npz'
 if k.exists():return cuda(np.load(k)['z'])
 net=net21(0) if card else None
 z=np.concatenate([np.load(OLD/'cache0.npz')['z'],np.load(R/'extra.npz')['z']])
 out=[]
 for i in range(0,len(z),192):
  t=cuda(z[i:i+192]);t=end42(net,t) if card else t
  out.append(pooled(t).cpu().numpy())
 a=np.concatenate(out);assert a.shape==(len(d['p']),3,3,768)
 save(f'pooled{card}',z=a)
 return cuda(a)
def main(card):
 assert torch.cuda.device_count()==1
 lock=guard(f'hour{card}');d=data();fit=d['p']==0;idx=np.flatnonzero(fit);ca=np.flatnonzero(d['p']==1)
 main_z=prepare(card,d)
 other_z=cuda(np.load(R/'pooled0.npz')['z']) if card else main_z
 g=d['g'];w=cuda(1/np.bincount(g)[g]);s=cuda(np.median(d['x'][fit].std(1),0));y=cuda(d['y'])
 v=cuda(features(d,fit));a=cuda(d['x'][:,-3:].mean(1)[:,None]);orig=cuda(cached())
 code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
 if not card:table('kernel',[[h,*overlap()[j],*kernel('pre')[j]] for j,h in enumerate(HOURS)],'hour patch1 patch2 patch3 k10 k60 k120 k240 k480')
 for sd in SDS:
  for key in JOBS[card]:
   z=main_z if key=='after' else other_z
   runid=f'hour_{key}_{sd}';path=R/(runid+'.npz')
   if path.exists():
    prev=np.load(path)['code'].item()
    # First worker already ran all card-0 variants with the intended pre-FFN cache.
    assert prev==code or (card==0 and prev=='fe48a290537890325f764389aec47fdbc1831bd828c09f322639c2a25c332189')
    continue
   torch.manual_seed(sd+2000);rng=np.random.default_rng(sd+2000)
   net=Head(key).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.01)
   def pred(i,detail=False):return net(z[i],v[i],orig[i],a[i],s,detail)
   def err(i):return ((abs(pred(i)-y[i])/s).mean((1,2))*w[i]).sum()
   hist=[];best=np.inf
   for e in range(21):
    if e:
     ids=rng.permutation(idx)
     for k in range(0,len(idx),192):
      j=ids[k:k+192]
      loss=err(j)*len(idx)/(len(j)*28);opt.zero_grad(set_to_none=True);loss.backward()
      nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
    if e in (0,1,2,4,8,12,20):
     with torch.no_grad():val=float(sum(err(i) for i in np.array_split(ca,16))/17)
     hist.append([e,val,0])
     if val<best:
      params={k:t.detach().clone() for k,t in net.state_dict().items()};ep=e;best=val
   hist[np.argmin(np.asarray(hist)[:,1])][2]=1
   net.load_state_dict(params)
   with torch.no_grad():
    out,rate,correction=zip(*(pred(i,True) for i in np.array_split(np.arange(len(g)),80)))
    f=torch.cat(out);assert abs(float((((f[ca]-y[ca]).abs()/s).mean((1,2))*w[ca]).sum()/17)-best)<.00002
    assert torch.isfinite(f).all()
   tmp=R/(runid+'.tmp');torch.save(params,tmp);tmp.replace(R/(runid+'.pt'))
   save(runid,code=code,y=f.cpu().numpy(),curve=np.array(hist),rate=torch.cat(rate).cpu().numpy(),corr=torch.cat(correction).cpu().numpy())
   print(key,sd,ep,round(best,6),flush=True)
 print('done',card)
if __name__=='__main__':main(int(sys.argv[1]))

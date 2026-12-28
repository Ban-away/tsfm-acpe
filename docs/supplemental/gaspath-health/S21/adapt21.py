from encode21 import *
def device(v):return torch.as_tensor(v,device='cuda')
def jobs():
 return [(0,mode,k) for mode in ('static','level','demean','trend','external','light') for k in seeds]+[(n,'trend',seed) for n,seed in enumerate(seeds,1)]
def tag(rd,mode,k):return f'{rd}_{mode}_{k}'
class Context:
 def __init__(self,data,rd):
  enc=np.load(R/f'enc{rd}.npz')
  net=net21(rd)
  self.tail=nn.Sequential(net.encoder.block[-1].layer[2],net.encoder.final_layer_norm)
  self.tail.requires_grad_(False).eval()
  self.s=device(enc['s']);self.b=device(enc['b']);self.scale=float(enc['scale'])
  self.features=device(data['features'].astype('f'))
  self.q=torch.cat([self.features,device(enc['q'])],1)
  self.d=device(data['dist'].astype('f'))
  self.origin=device(np.arange(len(data['Y']))-data['step'])
  self.ref=self.b[self.origin.unique()[:,None]+torch.arange(48,device='cuda')].mean(1)
  self.gid=self.origin.unique(return_inverse=True)[1]
  self.z=device(data['err'].astype('f'))
  self.lag=torch.arange(-48,0,device='cuda')
  self.t=self.lag.float()+24.5
  self.t=self.t/self.t.norm()
  self.sig=str(enc['sig'])
class Memory(nn.Module):
 def __init__(self,mode):
  super().__init__()
  self.mode=mode
  self.side=mode in ['light','external']
  self.dyn=mode!='static'
  if self.dyn:
   self.map=nn.Linear(15 if mode=='light' else 111,48,bias=False)
   self.amp=nn.Parameter(torch.tensor([-1.,0.,1.]))
   if self.side:self.final=nn.Linear(3,1,bias=False)
   else:self.out=nn.Linear(3,768,bias=False)
  if mode!='light':
   self.read=nn.Linear(768,1,bias=False)
   nn.init.normal_(self.read.weight,std=0.001)
 def weight(self,c,j):
  i=j[:,None]+c.lag
  f=c.features if self.mode=='light' else c.q
  # Each head shares its query and key projection.
  u=self.map(f[j]).view(-1,1,3,16);v=self.map(f[i]).view(-1,48,3,16)
  content=(u*v).sum(-1)/4
  delta=(c.d[j,None]-c.d[i]).square().sum(2).clamp(max=80.)
  scores=content-0.5*delta[:,:,None]*F.softplus(self.amp)
  w=scores.softmax(1).transpose(1,2)
  if self.mode!='level':w=w-w.mean(2,keepdim=True)
  if self.mode in ('trend','light','external'):w=w-(w*c.t).sum(2,keepdim=True)*c.t
  return w
 def output(self,c,j,memory):
  if self.mode=='light':return self.final(memory).flatten()
  h=c.b[j]
  if self.dyn and not self.side:
   # Add the memory heads to the original group output before the final pretrained FFN.
   h=c.tail(c.s[j]+c.scale*self.out(memory))
  est=self.read(h-c.ref[c.gid[j]]).flatten()
  if self.side:est=est+self.final(memory).flatten()
  return est
 def forward(self,c,j):
  u=None
  if self.dyn:
   w=self.weight(c,j)
   u=(w*c.z[j[:,None]+c.lag][:,None,:]).sum(2)
  return self.output(c,j,u)
def sample(data,sd):
 j=np.flatnonzero((data['step']>=48)&(data['period']==0))
 g=data['grp'][j]
 _,ix,cnt=np.unique(g,return_counts=True,return_inverse=True)
 p=1/cnt[ix]
 return device(np.random.default_rng(sd).choice(j,(500,128),p=p/p.sum()))
def digest(c):
 return hashlib.sha256(Path(__file__).read_bytes()+(R/'base.npz').read_bytes()+c.sig.encode()).hexdigest()
@torch.no_grad()
def allpred(model,c,j):
 return torch.cat([model(c,b) for b in j.split(512)]).cpu().numpy()
def train(data,rd,mode,sd,c):
 job=tag(rd,mode,sd);file=R/(job+'.pt')
 sig=digest(c)
 if file.exists():
  ck=torch.load(file,map_location='cpu',weights_only=True)
  assert ck['sig']==sig and (R/(job+'.npz')).exists();print('verified',job);return
 torch.manual_seed(sd)
 m=Memory(mode).cuda()
 opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01)
 batches=sample(data,sd)
 losslog=[]
 for it,j in enumerate(batches):
  opt.zero_grad(set_to_none=True)
  pred=m(c,j)
  loss=F.smooth_l1_loss(pred,c.z[j],beta=.75)
  loss.backward()
  torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
  opt.step()
  if it%100==99:losslog.append(float(loss.detach()))
 assert np.isfinite(losslog).all()
 m.eval()
 ix=np.flatnonzero(data['step']>=48)
 pred=allpred(m,c,device(ix));assert np.isfinite(pred).all()
 ck=dict(state=m.state_dict(),sig=sig,job=job)
 cache(job,j=ix,pred=pred,loss=losslog)
 tmp=file.with_suffix('.partial');torch.save(ck,tmp);tmp.replace(file)
 print('done',job,round(losslog[-1],5),sum(v.numel() for v in m.parameters()))
def main(worker):
 lock=guard('adapt'+str(worker));data=load();c=None
 for n,(rd,mode,k) in enumerate(jobs()):
  if n%2!=worker:continue
  if c is None or rd!=cur:c=Context(data,rd);cur=rd
  train(data,rd,mode,k,c)
 print('COMPLETE',worker)
if __name__=='__main__':main(int(sys.argv[1]))

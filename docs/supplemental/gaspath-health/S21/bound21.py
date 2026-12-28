from adapt21 import *
from trials21 import shift_key
def jobsB():
 return [(0,mode,k) for mode in ('bounded','strict','frozen','tiny') for k in seeds]+[(n,'bounded',seed) for n,seed in enumerate(seeds,1)]
def restrict(w,cap):
 suffix=w.flip(-1).cumsum(-1).flip(-1)
 return w*(cap/suffix.abs().amax(-1,keepdim=True).clamp(min=cap))
class Controlled(nn.Module):
 def __init__(self,mode):
  super().__init__();self.mode=mode
  self.tiny=mode=='tiny'
  self.map=nn.Linear(15 if self.tiny else 111,48,bias=False)
  self.amp=nn.Parameter(torch.tensor([-1.,0.,1.]))
  if mode in ('bounded','strict'):
   self.out=nn.Linear(45,768,bias=False)
  self.gate=nn.Linear(60 if self.tiny else 768,4)
  nn.init.zeros_(self.gate.bias);nn.init.normal_(self.gate.weight,std=.003)
 def forward(self,c,j,cap=.2):
  i=j[:,None]+c.lag
  f=c.features if self.tiny else c.q
  u=self.map(f[j]).view(-1,1,3,16);v=self.map(f[i]).view(-1,48,3,16)
  content=(u*v).sum(-1)/4
  delta=(c.d[j,None]-c.d[i]).square().sum(2).clamp(max=80.)
  scores=content-0.5*delta[:,:,None]*F.softplus(self.amp)
  w=scores.softmax(1).transpose(1,2)
  relative=c.features[j,None,:]-torch.bmm(w,c.features[i])
  value=relative.flatten(1)
  if self.tiny:h=torch.cat([c.features[j],value],1)
  elif self.mode=='frozen':h=c.b[j]
  else:h=c.tail(c.s[j]+c.scale*self.out(value))
  gate=self.gate(h)
  # Boundary features pass through the original last FFN, temperature values bypass it.
  signed=(gate[:,:3].tanh().unsqueeze(2)*w).sum(1)
  signed=signed-signed.mean(1,keepdim=True)
  signed=signed-(signed*c.t).sum(1,keepdim=True)*c.t
  if self.mode!='strict':signed=signed+cap*gate[:,3,None].sigmoid()/48.
  return restrict(signed,cap)
def work(rd,mode,sd,c,d,tr):
 name='B'+tag(rd,mode,sd)
 path=R/(name+'.pt')
 sign=hashlib.sha256((digest(c)+Path(__file__).read_text()).encode()).hexdigest()
 if path.exists():
  ck=torch.load(path,map_location='cpu',weights_only=True)
  assert ck['sig']==sign and (R/(name+'.npz')).exists();print('verified',name);return
 torch.manual_seed(sd);m=Controlled(mode).cuda()
 opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01)
 for j in sample(d,sd):
  opt.zero_grad(set_to_none=True);weights=m(c,j)
  pred=(weights*c.z[j[:,None]+c.lag]).sum(1)
  loss=F.smooth_l1_loss(pred,c.z[j],beta=.75)
  loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
  opt.step()
 m.eval()
 ix=device(np.flatnonzero((d['period']>0)&(d['step']>=48)));result={}
 with torch.inference_mode():
  for cap in ([.2,.1,.4] if mode=='bounded' and rd==0 else [.2]):
   z=torch.cat([m(c,j,cap) for j in ix.split(384)]).cpu().numpy()
   assert np.isfinite(z).all() and abs(z[:,::-1].cumsum(1)).max()<cap+2e-6
   if mode=='strict':assert abs(z.sum(1)).max()<2e-6
   result['w'+str(round(cap*100))]=z
 cache(name,j=ix.cpu().numpy(),**result)
 tmp=path.with_suffix('.partial');torch.save(dict(sig=sign,state=m.state_dict()),tmp);tmp.replace(path)
 print('done',name,float(loss.detach()),sum(p.numel() for p in m.parameters()))
def runB(worker):
 lock=guard('bound'+str(worker));d=load();c=None
 for num,(rd,mode,sd) in enumerate(jobsB()):
  if num%2!=worker:continue
  if c is None or cur!=rd:c=Context(d,rd);cur=rd
  work(rd,mode,sd,c,d,None)
 print('COMPLETE',worker)
if __name__=='__main__':runB(int(sys.argv[1]))

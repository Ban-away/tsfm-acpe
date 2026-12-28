from block30 import *
from thermal30 import fieldv
import time
class Odd(nn.Module):
 def __init__(self,mode):
  super().__init__();self.mode=mode
  self.u=nn.Linear(12,16,bias=False);self.up=nn.Linear(16,768,bias=False)
  self.base=nn.Linear(12,1,bias=False);self.out=nn.Linear(768,1,bias=False)
  self.e0=nn.Linear(27,96,bias=False);self.e1=nn.Linear(16,96,bias=False)
  self.pair=nn.Sequential(nn.SiLU(),nn.Linear(96,88),nn.SiLU(),nn.Linear(88,1,bias=False))
  nn.init.zeros_(self.base.weight)
  nn.init.normal_(self.out.weight,std=.001)
 def forward(self,c,j,x=None):
  if x is None:x=c.v[j]
  z=self.u(x).tanh()
  if self.mode=='smallnet':
   a=self.e0(c.x[j]);b=self.e1(z)
   d=(self.pair(a+b)-self.pair(a-b))/2
  else:
   s=c.s[j];u=.15*c.scale*self.up(z)
   if self.mode=='positive':h=c.tail(s+u)
   elif self.mode=='oneway':h=c.tail(s+u)-c.b[j]
   else:
    a,b=c.tail(torch.cat([s+u,s-u],0)).chunk(2)
    h=(a-b)/2
   d=self.out(h/c.std)
  return (self.base(x)+d).flatten()
def fit(c,d,mode,sd):
 name=mode+'_'+str(sd);dst=R/(name+'.npz');pt=R/(name+'.pt')
 key=sig(__file__,D/'thermal30.py',D/'addition.md')+c.tag
 if dst.exists():
  z=np.load(dst);assert z['sig']==key and pt.exists()
  return z['row'].tolist()
 torch.manual_seed(sd);m=Odd(mode).cuda()
 idx=np.flatnonzero((d['period']==0)&(d['step']>0))
 g=d['grp'][idx];_,a,n=np.unique(g,return_inverse=True,return_counts=True)
 wt=1/n[a]/len(n);batches=ten(np.random.default_rng(sd).choice(idx,(480,192),p=wt))
 opt=torch.optim.AdamW(m.parameters(),lr=.00065,weight_decay=.03)
 start=time.time()
 for j in batches:
  pred=m(c,torch.cat([j,j-1]))
  y,z=pred.chunk(2)
  loss=F.smooth_l1_loss(y-z,c.e[j]-c.e[j-1],beta=.35)+.03*pred.square().mean()
  opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),.6);opt.step()
 assert torch.isfinite(loss)
 m.eval()
 with torch.no_grad():
  ii=ten(np.arange(len(c.e)));b=torch.cat([m(c,batch) for batch in ii.split(512)])
  j=ii[::31];zero=abs(m(c,j,c.v[j]*0)).max().item()
  odd=abs(m(c,j,c.v[j])+m(c,j,-c.v[j])).max().item()
  if mode not in ('positive','oneway'):assert max(odd,zero)<1.e-5
  assert torch.isfinite(b).all()
  row=[sum(t.numel() for t in m.parameters() if t.grad is not None),480,float(loss),zero,odd]
  tmp=pt.with_suffix('.partial');torch.save({'sig':key,'weights':m.state_dict()},tmp);tmp.replace(pt)
  cache(name,b=b.cpu().numpy(),sig=key,row=row)
 print('done',name,round(time.time()-start,1),row,flush=True)
 return row
def main(worker):
 lock=guard('extra'+str(worker));d=data();x=ten(fieldv(d).astype('f'))
 jobs=[(m,0,s) for s in seeds for m in ['odd','oneway','positive','smallnet']]+[('oddrandom',r,s) for r,s in enumerate(seeds,1)]
 c=None;rows=[]
 for i,(mode,rd,sd) in enumerate(jobs):
  if i%2!=worker:continue
  if c is None or rd!=cur:
   if c is not None:del c
   c=Context(d,rd);cur=rd;c.v=x;c.std=c.b[d['period']==0].std()
  rows.append([mode,rd,sd,*fit(c,d,mode,sd)])
 write('extra'+str(worker),rows,'method random seed parameters steps last_loss zero_error odd_error')
 print('COMPLETE extra',worker)
if __name__=='__main__':main(int(sys.argv[1]))

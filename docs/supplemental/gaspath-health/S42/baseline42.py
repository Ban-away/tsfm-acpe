"""Persistence, smoothed histories, multivariate ridge, a small MLP and a GRU. Same information cutoff."""
from base42 import *
import torch
from torch import nn
torch.set_num_threads(2)
class Small(nn.Module):
 def __init__(self,kind):
  super().__init__();self.kind=kind
  if kind=='mlp':self.core=nn.Sequential(nn.Linear(144,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU())
  else:self.core=nn.GRU(3,64,batch_first=True)
  self.head=nn.Linear(64,9);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
 def forward(self,x):
  q=self.core(x.flatten(1)) if self.kind=='mlp' else self.core(x)[1][0]
  return self.head(q).reshape(-1,3,3)+x[:,-3:].mean(1)[:,None,:]
def main():
 lock=guard('baseline')
 if (R/'baseline.npz').exists():return
 d=data();x=d['x'];y=d['y'];g=d['g'];p=d['p'];tr=p==0;ca=p==1
 assert not set(g[tr])&set(g[ca])
 scale=np.median(x[tr].std(1),0)
 pred={};stats=[]
 def tile(a):return np.broadcast_to(a[:,None,:],y.shape)
 for k in [1,3,6,18,48]:pred['recent'+str(k)]=tile(x[:,-k:].mean(1))
 for a in [1,3,6,12,24]:
  pred['ewma'+str(a)]=tile(np.average(x,axis=1,weights=.5**(np.arange(47,-1,-1)/a)))
 pred['anchor']=np.zeros_like(y)
 def score(z):return mean(abs(z[ca]-y[ca])/scale,g[ca]).mean()
 j=min([k for k in pred if k.startswith('ewma')],key=lambda k:score(pred[k]))
 pred['ewma']=pred[j]
 for k in list(pred):stats.append([k,0,0,score(pred[k]),int(k==j)])
 # Residualize around recent 30 min. Include intercept and every response history.
 wt=1/np.bincount(g)[g]
 for label in ['full','summary']:
  if label=='full':q=x.reshape(len(x),-1)
  else:q=np.column_stack([stat(x[:,-k:],1) for k in [1,3,6,12,18,24,48] for stat in (np.mean,np.std)]+[x[:,-1]-x[:,0]])
  f=np.c_[(q-q[tr].mean(0))/q[tr].std(0).clip(1e-8)/np.sqrt(q.shape[1]),np.ones(len(q))]
  a=f[tr];w=wt[tr]/28;B=a.T*w@a;C=(a.T*w)@(y-pred['recent3'])[tr].reshape(len(a),-1)
  best=np.inf;rows=[]
  for penalty in 10.**np.arange(-7,2):
   H=np.linalg.solve(B+np.diag([penalty]*(len(B)-1)+[0.]),C)
   out=pred['recent3']+(f@H).reshape(y.shape)
   s=score(out);rows.append(['ridge_'+label,0,penalty,s,0])
   if s<best:best=s;pred['ridge_'+label]=out;chosen=len(rows)-1
  rows[chosen][-1]=1;stats+=rows
  print(label,best,flush=True)
 X=torch.as_tensor(x/scale,dtype=torch.float32);Y=torch.as_tensor(y/scale,dtype=torch.float32)
 W=torch.as_tensor(wt,dtype=torch.float32)
 for kind in ('mlp','gru'):
  for seed in (420,421):
   torch.manual_seed(seed);rng=np.random.default_rng(seed);net=Small(kind)
   opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.01)
   best=np.inf;hist=[]
   for epoch in range(1,13):
    order=rng.permutation(np.flatnonzero(tr))
    for i in range(0,len(order),192):
     ix=order[i:i+192];loss=((net(X[ix])-Y[ix]).abs().mean((1,2))*W[ix]).mean()*len(order)/28
     opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
    if epoch in (1,2,4,8,12):
     with torch.no_grad():
      err=torch.cat([(net(X[q])-Y[q]).abs().mean((1,2)) for q in np.array_split(np.flatnonzero(ca),40)])
      s=float(err@W[ca]/17);hist.append([kind,seed,epoch,s,0])
      if s<best:
       best=s;chosen=len(hist)-1;state={k:v.clone() for k,v in net.state_dict().items()}
   hist[chosen][-1]=1;stats+=hist;net.load_state_dict(state)
   with torch.no_grad():
    out=torch.cat([net(q) for q in X.split(192)]).numpy()*scale
    pred[f'{kind}_{seed}']=out
    assert abs(score(out)-best)<.00001
   print(kind,seed,best,flush=True)
 for k,u in pred.items():assert np.isfinite(u).all() and u.shape==y.shape,k
 table('baseline',stats,'method seed parameter calibration selected')
 save('baseline',**pred)
if __name__=='__main__':main()

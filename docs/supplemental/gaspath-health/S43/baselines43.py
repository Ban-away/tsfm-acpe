"""Low complexity controls. All forecasts have the same time cutoff."""
from base43 import *
import torch
from torch import nn
torch.set_num_threads(2)
def prev():
 with np.load(R/'extra.npz') as ex:
  a=np.r_[np.load(OLD/'cache0.npz')['median'],ex['median']]
  b=np.stack([np.r_[np.load(OLD/f'rel_pre_self_{s}.npz')['y'],ex[str(s)]] for s in range(420,425)])
 return a,b
def run():
 lock=guard('baselines')
 if (R/'baselines.npz').exists():return
 d=data();g=d['g'];x=d['x'];y=d['y'];p=d['p'];tr=p==0;cal=p==1;fit=np.flatnonzero(tr);ca=np.flatnonzero(cal)
 a=x[:,-3:].mean(1)[:,None];v=features(d,tr);v=v.reshape(len(g),-1)
 orig,self5=prev();coeff=pd.read_csv('reports/s42_codex/linear.csv').scale.values.reshape(3,3).T
 pred={'orig':orig[None],'s42':self5,'scale':(a+(orig-a)*coeff)[None]}
 # Verify weighted LAD slopes against the S42 export. No test errors enter the slopes.
 w=1/np.bincount(g)[g]
 for t in range(3):
  for k in range(3):
   dx=orig[:,t,k]-a[:,0,k];z=tr&(abs(dx)>1.e-9)
   slopes=(y[z,t,k]-a[z,0,k])/dx[z];wt=abs(dx[z])*w[z];i=slopes.argsort()
   assert abs(coeff[t,k]-slopes[i[np.flatnonzero(wt[i].cumsum()>=wt.sum()*.5)[0]]])<1.e-7
 rows=[];kappa=[]
 for j,base in enumerate(self5):
  # Linear adjustment of the frozen S42 estimate with the same contrasts.
  dd=d.copy();dd['y']=y-base+a
  ans,fit0=linear_fit(dd,v,tr,cal,'add_linear')
  pred.setdefault('add_linear',[]).append(ans-a+base);kappa.append([j+420,*fit0])
 t0=lambda v:torch.as_tensor(v,dtype=torch.float32)
 X=t0(v);Y=t0(y);s=t0(np.median(x[tr].std(1),0));W=t0(w)
 for sd in range(420,425):
  for key in ['lag_mlp','add_mlp']:
   torch.manual_seed(1000+sd);rng=np.random.default_rng(1000+sd)
   ref=t0(a if key=='lag_mlp' else self5[sd-420])
   net=nn.Sequential(nn.Linear(30,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),nn.Linear(96,9))
   nn.init.zeros_(net[-1].weight);nn.init.zeros_(net[-1].bias)
   opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.01)
   def model(j):return ref[j]+net(X[j]).reshape(-1,3,3)*s
   def loss(j):return ((abs(model(j)-Y[j])/s).mean((1,2))*W[j]).sum()
   hist=[];best=np.inf
   for e in range(13):
    if e:
     ids=rng.permutation(fit)
     for q in range(0,len(ids),192):
      i=ids[q:q+192];opt.zero_grad(set_to_none=True)
      err=loss(i)*len(fit)/(28*len(i));err.backward()
      nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
    if e in (0,1,2,4,8,12):
     with torch.no_grad():err=float(loss(ca)/17)
     if err<best:best=err;chosen=e;params={k:u.detach().clone() for k,u in net.state_dict().items()}
     hist.append([key,sd,e,err])
   net.load_state_dict(params)
   for l in hist:rows.append(l+[int(l[2]==chosen)])
   with torch.no_grad():ans=model(np.arange(len(X))).numpy()
   assert np.isfinite(ans).all()
   pred.setdefault(key,[]).append(ans)
 table('external_mlp',rows,'method seed epoch validation selected')
 table('external_linear',kappa,'seed method penalty validation')
 save('baselines',**{k:np.array(v) for k,v in pred.items()})
 print('completed',list(pred))
if __name__=='__main__':run()

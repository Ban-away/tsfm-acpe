"""Evaluate fixed model outputs; weight each segment equally, except for the explicit position counts."""
from base42 import *
from cross39 import mark,score
def predictions():
 ans={}
 a=np.load(R/'baseline.npz')
 for k in ['anchor','recent1','recent3','recent6','recent18','recent48','ewma','ridge_full','ridge_summary']:
  ans[k]=a[k][None]
 for k in ('mlp','gru'):ans[k]=np.stack([a[f'{k}_{s}'] for s in [420,421]])
 for card in (0,1):
  prefix='random_' if card else ''
  cache=np.load(R/f'cache{card}.npz')
  ans[prefix+'native']=cache['median'][None]
  if not card:ans['separate']=cache['independent'][None]
  tr=np.load(R/f'train{card}.npz')
  for k in ('inside','outside','relative','hidden'):
   ans[prefix+k]=np.stack([tr[f'{k}_{seed}'] for seed in (420,421)])
 return ans
def watch(d,exclude=-1):
 g=d['g'];sel=(d['p']==1)&(g!=exclude);x=d['x'][:,:,[0,2]]
 a=x[:,-6:-3].mean(1);b=x[:,-3:].mean(1);s=score(a,b)
 l=np.nextafter(mark(s[sel],g[sel]),np.inf)
 q=np.sign(b)*(s>l);f=(q!=0).any(1)
 cost=mean(f[sel],g[sel]).mean()
 assert cost<=.0100001 and (l>0).all()
 def held(y):
  z=y[..., [0,2]]
  return (z*q[:,None,:]>l).any(-1)
 return l,f,held,cost
def main():
 d=data();g=d['g'];p=d['p'];case=d['case'];y=d['y']
 methods=predictions();ids=p==2
 assert len(methods)>=20 and (d['pos'][ids]>=15).all()
 masks={'cal':p==1,'all':ids,'disjoint':ids&(d['pos']%28==15),'moving':ids&d['move'],'quiet':ids&~d['move'],'other':ids&~case,'case':ids&case}
 rng=np.random.default_rng(4215)
 rows=[];paired=[];seeds=[]
 for sample,w in masks.items():
  G=g[w];n=len(set(G));per={}
  boot=((rng.integers(0,n,size=(5000,10,1))+np.arange(3))%n).reshape(5000,30)[:,:n]
  for k,out in methods.items():
   assert out.shape[1:]==y.shape and np.isfinite(out).all()
   raw=np.stack([mean(abs(z[w]-y[w]),G) for z in out])
   mat=raw.mean(0);flat=mat.mean(1);per[k]=flat
   rows.append([sample,k,w.sum(),n,*flat.mean(0),*mat.mean(0).T.ravel()])
   if sample=='all':
    for i,r in enumerate(raw):
     seeds.append([k,420+i if len(out)>1 else 0,*r.mean((0,1))])
  if sample in ['case','cal']:continue
  for k in ['inside','native','relative','hidden']:
   for j,b in per.items():
    if k==j:continue
    x=per[k]-b;l,h=np.quantile(x[boot].mean(1),[.025,.975],axis=0)
    for t,key in enumerate('TNP'):
     paired.append([sample,k,j,key,n,x[:,t].mean(),l[t],h[t],sum(x[:,t]<0),sum(x[:,t]>0)])
 table('errors',rows,'subset method positions groups T N P T1 T3 T6 N1 N3 N6 P1 P3 P6')
 table('seeds',seeds,'method seed T N P')
 table('paired',paired,'subset method other variable groups diff lower upper improved worse')
 alarms=[];report=[];counts=[];drop=[]
 for ex in [-1,*range(28,45)]:
  L,f,held,cost=watch(d,ex)
  true=held(y);tot=f&ids
  drop.append([*L,cost,sum(tot),len(set(g[tot])),sum(tot&case),sum(true[tot,-1]),sum(true[tot&~case,-1])])
  if ex>=0:continue
  for label,mask in [('cal',p==1),('all',ids),('other',ids&~case),('case',ids&case),('disjoint',masks['disjoint'])]:
   w=f&mask;ns=len(set(g[w]))
   if not ns:continue
   rate=mean(f[mask],g[mask]).mean()
   counts.append([label,*L,mask.sum(),sum(w),ns,rate,*true[w].sum(0)])
   for k,z in methods.items():
    val=np.stack([held(v)[w] for v in z]);r=true[w]
    assert k!='recent3' or val.all()
    for t,hour in enumerate([1,3,6]):
     yy=r[:,t];pp=val[:,:,t]
     loss=(pp!=yy).astype(float).mean(0)
     miss=(~pp&yy).sum(1).mean();false=(pp&~yy).sum(1).mean()
     alarms.append([label,k,hour,len(yy),ns,yy.sum(),len(yy)-yy.sum(),miss,false,loss.mean(),mean(loss,g[w]).mean()])
 table('confirmation',counts,'subset T P positions flagged affected rate stays1 stays3 stays6')
 table('persist',alarms,'subset method hour flagged groups stayed ended missed false_hold wrong equal')
 table('drop',[[tag,*row] for tag,row in [('all',drop[0]),('min',np.min(drop[1:],0)),('max',np.max(drop[1:],0))]],'calibration T P budget flagged groups focus stays6 other_stays6')
if __name__=='__main__':main()

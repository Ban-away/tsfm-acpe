"""Additional controlled comparisons, including first position per observed spell."""
from compare42 import *
def linear(a,d):
 tr=d['p']==0;y=d['y'];g=d['g'];w=1/np.bincount(g)[g]
 current=a['recent3'][0];res=a['native'][0]-current
 pred=current.copy();rows=[]
 for j,k in enumerate('TNP'):
  for i,h in enumerate([1,3,6]):
   x=res[:,i,j];sel=tr&(abs(x)>1.e-9)
   r=(y[sel,i,j]-current[sel,i,j])/x[sel];mass=w[sel]*abs(x[sel])
   order=r.argsort();beta=r[order[np.searchsorted(mass[order].cumsum(),mass.sum()/2)]]
   pred[:,i,j]+=beta*x;rows.append([k,h,beta,sel.sum()])
 table('linear',rows,'channel hour scale points')
 return pred[None]
def main():
 d=data();a,_,_=extended();p=d['p'];g=d['g'];y=d['y'];test=p==2
 a['linear']=linear(a,d)
 scores=[]
 for key in ['postself','shared']:
  files=[np.load(R/f'rel_pre_{key}_{seed}.npz') for seed in (420,421)]
  a[key]=np.stack([q['y'] for q in files])
  for seed,q in zip([420,421],files):
   for e in q['train']:scores.append([key,seed,*e])
 table('control_fit',scores,'mode seed epoch score selected')
 rng=np.random.default_rng(4227);rows=[];pairs=[];per=[];short=[]
 L,flag,h,cost=watch(d)
 first=flag&np.r_[True,(np.diff(g)!=0)|~flag[:-1]]
 # This subset never consults the future to decide whether the current position starts a spell.
 for qname,idx in [('full',flag&test),('other',flag&test&~d['case']),('first',first&test),('first_other',first&test&~d['case'])]:
  for i,hour in enumerate([1,3,6]):
   truth=h(y)[idx,i]
   for name,out in a.items():
    got=np.stack([h(z)[idx,i] for z in out])
    err=(got!=truth).mean(0)
    per.append([qname,hour,name,len(err),len(set(g[idx])),sum(truth),sum(~truth),(~got&truth).sum(1).mean(),(got&~truth).sum(1).mean(),err.mean(),mean(err,g[idx]).mean()])
 for tag,q in [('cal',p==1),('all',test),('moving',test&d['move']),('other',test&~d['case']),('disjoint',test&(d['pos']%28==15))]:
  G=g[q];n=len(set(G));mat={}
  boot=((rng.integers(0,n,size=(5000,10,1))+np.arange(3))%n).reshape(-1,30)[:,:n]
  for name,out in a.items():
   v=np.mean([mean(abs(z[q]-y[q]),G) for z in out],axis=0)
   mat[name]=np.column_stack([v.mean(1),v[:,:,0],v[:,:,1],v[:,:,2]])
   rows.append([tag,name,q.sum(),n,*mat[name].mean(0)])
  if tag=='cal':continue
  for other,m in mat.items():
   if other=='pre_self':continue
   b=mat['pre_self']-m;lo,hi=np.quantile(b[boot].mean(1),[.025,.975],axis=0)
   for j,k in enumerate('T N P T1 T3 T6 N1 N3 N6 P1 P3 P6'.split()):
    pairs.append([tag,other,k,n,b[:,j].mean(),lo[j],hi[j],sum(b[:,j]<0),sum(b[:,j]>0)])
 # All input+outcome positions on the 14-hour grid are disjoint.
 for j in range(45,75):
  w=np.flatnonzero((g==j)&(d['pos']%28==15));assert np.all(np.diff(d['pos'][w])>=28)
 table('method',rows,'subset method points groups T N P T1 T3 T6 N1 N3 N6 P1 P3 P6')
 table('position',pairs,'subset other metric groups effect lower upper improved worse')
 table('episodes',per,'subset hour method points groups sustained ended missed false_hold wrong equal')
if __name__=='__main__':main()

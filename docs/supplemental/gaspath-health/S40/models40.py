"""Replay only; S38 residuals already selected by forward fits on early segments."""
from base40 import *
def main(family="pred"):
 d=data();ix,ref,cal,g=old.evaluation(d);f=d['first'];rank=d['rank'];gid=g[~cal]
 focus=np.load('runs/s21_codex/base.npz')['case'][ix[~cal]]
 new=f[rank[ix],None]+np.arange(48)
 assert (new[:,-1]<ix-1).all() and np.array_equal(ix,d['ix'])
 active=(d['move'][ix]|d['move'][ix-1])[~cal]
 assert np.array_equal(d['move'],np.ptp(d['h'][:,-30:,0],axis=1)>=50.)
 cache={'plain':d['c']}
 for no,labels in enumerate([['quadratic','history','native','middle','outside'],['native','middle']]):
  file='add' if family in ['branch','forced'] else family
  with np.load(f'runs/s38_codex/{file}{no}.npz') as q:
   for name in labels:
    if file=='add' and name=='quadratic':continue
    key=('quadratic_'+name+('_on' if family=='forced' else '')) if file=='add' else name
    cache[('random_' if no else '')+name]=q[key]
 rows=[];pair=[];div=[]
 rng=np.random.default_rng(4002)
 boot=((rng.integers(0,30,size=(5000,10,1))+np.arange(3))%30).reshape(5000,30)
 for mode in ['fixed','reset']:
  saved={}
  for method,y in cache.items():
   assert y.shape==d['c'].shape and np.isfinite(y).all()
   A=y[ref].mean(1);B=y[new].mean(1)
   x=y[ix-1]-A;z=y[ix]-A
   s=old.score(x,z);L=old.mark(s[cal],g[cal]) if mode=='reset' else d['limits']
   raw_cost=by((s[cal]>L).any(1),g[cal]).mean()
   # Converting the observed normalized quantile back to physical units can round down by one ULP.
   if mode=='reset':L=np.nextafter(L,np.inf)
   cost=by((s[cal]>L).any(1),g[cal]).mean()
   if mode=='reset':assert cost<=.01000001
   sub=lambda a:a[~cal][:,[0,2]]
   x,z,h=sub(x),sub(z),sub(B-A);l=L[[0,2]]
   pos=(np.minimum(x,z)>l);neg=(np.maximum(x,z)<-l)
   b=pos|neg;flag=b.any(1)
   src=((pos&(h>l))|(neg&(h<-l))).any(1)
   local=(old.score(x-h,z-h)>l).any(1)
   add=sum(.5*(~b&(np.minimum(sign*x,sign*z)+2>l)) for sign in [-1,1])
   vals=np.column_stack([by(flag,gid),by(add[:,0],gid),by(add[:,1],gid)])
   runs=sum(len(spells(flag[gid==j])) for j in np.unique(gid))
   rows.append([mode,method,*l,raw_cost,cost,len(gid),sum(flag),sum(src),runs,sum(local),sum(local&flag),sum(local&focus),sum(local&~focus),*vals.mean(0),sum(active),sum(flag&active),sum(src&active),by(flag[active],gid[active]).mean()])
   saved[method]=flag,vals
  for m,n in [('middle','native'),('middle','outside'),('middle','random_middle'),('random_middle','random_native'),('middle','history'),('middle','plain')]:
   a,x=saved[m];b,y=saved[n]
   for label,q in [('all',np.ones(len(a),bool)),('moving',active)]:
    div.append([mode,m,n,label,sum(q),sum(q&a&b),sum(q&a&~b),sum(q&~a&b),len(set(gid[q&(a!=b)]))])
   for k,key in enumerate(['background','add_T','add_P']):
    dif=x[:,k]-y[:,k];lo,hi=np.quantile(dif[boot].mean(1),[.025,.975])
    pair.append([mode,m,n,key,dif.mean(),lo,hi,sum(dif>0),sum(dif<0)])
 table(('' if family=='pred' else family+'_')+'models',rows,'mode method limit_T limit_P raw_calibration calibration positions confirmed boundary runs local common focus elsewhere equal add_T add_P moving moving_confirmed moving_boundary moving_equal')
 table(('' if family=='pred' else family+'_')+'paired',pair,'mode method other metric effect lower upper positive negative')
 table(('' if family=='pred' else family+'_')+'disagree',div,'mode method other sample positions both method_only other_only changed_groups')
if __name__=='__main__':
 import sys
 for family in (sys.argv[1:] or ['pred','extend','branch','forced']):main(family)

"""Identical decision positions and per-model joint calibration. No parameter selected on late runs."""
from sample41 import *
import base40 as o
def main():
 d=o.data();ix,pr,cal,g=o.old.evaluation(d);p=ix[~cal];groups=g[~cal];keys=np.unique(groups)
 assert (len(p),len(keys))==(16611,30)
 move=d['move'][p]|d['move'][p-1]
 assert sum(move)==4212
 rows=[];rates=[];compare=[];rng=np.random.default_rng(4102)
 case=np.load('runs/s21_codex/base.npz')['case']
 for choice in ('chosen','forced'):
  methods={'plain':d['c']}
  for card in [0,1]:
   cache=np.load(R/f'fit{card}.npz')
   for k in cache.files:
    if k.startswith(choice+'_'):methods[('random_' if card else '')+k[len(choice)+1:]]=cache[k]
  results={}
  for key,c in methods.items():
   assert c.shape==d['c'].shape and np.isfinite(c).all()
   r=c[pr].mean(1);z=c[ix]-r;x=c[ix-1]-r
   m=o.old.score(x,z);L=np.nextafter(o.old.mark(m[cal],g[cal]),np.inf)
   budget=o.by((m[cal]>L).any(1),g[cal]).mean()
   assert budget<=.01000001
   orig=m[~cal]>L
   def added(ch,delta):
    return sum(.5*((~orig[:,ch])&(np.minimum(sign*x[~cal,ch],sign*z[~cal,ch])+delta>L[ch])) for sign in [-1,1])
   joint=orig.any(1);tp=orig[:,[0,2]].any(1)
   stats=np.column_stack([joint,tp,added(0,2),added(2,2)])
   rates.append([choice,key,*L,budget,*[o.by(v,groups).mean() for v in stats.T],sum(joint),sum(tp),sum(tp&case[p])])
   for label,q in [('all',np.ones(len(p),bool)),('moving',move),('quiet',~move),('without_case',~case[p])]:
    val=np.column_stack([abs((c[p]-c[p-1])[q]),abs(z[~cal][q]),stats[q]])
    mat=np.stack([o.by(v,groups[q]) for v in val.T],1)
    results[label,key]=mat
    rows.append([choice,key,label,q.sum(),len(mat),*mat.mean(0)])
  for label in ('all','moving','quiet','without_case'):
   n=len(results[label,'plain'])
   boot=((rng.integers(0,n,size=(5000,10,1))+np.arange(3))%n).reshape(5000,30)[:,:n]
   for key in ['inside','plus_inside','direct','stats4']:
    for other in methods:
     if key==other:continue
     delta=results[label,key]-results[label,other]
     z=delta[boot].mean(1);lo,hi=np.quantile(z,[.025,.975],axis=0)
     for j,k in enumerate('T N P ref_T ref_N ref_P joint TP add_T add_P'.split()):
      v=delta[:,j];compare.append([choice,label,key,other,k,v.mean(),lo[j],hi[j],sum(v<0),sum(v>0)])
 save('errors',rows,'selection method subset total groups T N P level_T level_N level_P joint TP add_T add_P')
 save('limits',rates,'selection method limit_T limit_N limit_P budget joint TP add_T add_P count count_TP focus_TP')
 save('paired',compare,'selection subset method other metric change lower upper less more')
if __name__=='__main__':main()

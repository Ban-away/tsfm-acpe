"""One-sided start and trailing references with one joint budget. No current or previous target in reference."""
from sample41 import *
import base40 as o
def main():
 d=o.data();i=np.flatnonzero((d['i']>=13)&(d['p']>0));g=d['rank'][i];pos=d['i'][i];last=d['last'];f=d['first']
 cal=g<45;test=~cal
 focus=np.load('runs/s21_codex/base.npz')['case'][i]
 anchor=int(np.load('runs/s18_codex/focused_seconds.npz')['anchor'])
 offset=(d['end'][i]-28800-times()[anchor])/60
 assert np.all(offset[focus]%1==0) and offset[focus].min()<0
 idx=np.stack([f[g,None]+np.arange(12),i[:,None]+np.arange(-13,-1)],axis=1)
 assert np.all(idx<i[:,None,None]-1) and (d['rank'][idx]==g[:,None,None]).all()
 def diff(c):
  r=c[idx].mean(axis=2)
  return np.stack([c[i-1,None]-r,c[i,None]-r],axis=3)
 assert np.allclose(diff(d['c'][:,[0,2]]+np.c_[d['rank']*2,d['rank']*-2]),diff(d['c'][:,[0,2]]))
 def sc(x):return np.maximum(x.min(3),-x.max(3))
 def rates(q,mask):
  if not mask.any():return 0.
  return o.by(q[mask],g[mask]).mean()
 def both(e):return e.any(1).all(1)
 complete=(last[g]-f[g])>=96
 sets={'first':test&(pos<48),'second':test&(pos>=49)&(pos<96)&complete,'later':test&(pos>=48),'full':test}
 # First test after 24 h whose two observations both fall on day 2 ends at step 49.
 changes={}
 for style in ['step','ramp']:
  time=d['i']-12
  factor=(time>=0).astype(float) if style=='step' else np.clip((time+.5)/36,0,1)
  for tag,v in [('T',[1,0]),('P',[0,1]),('TP',[1,1])]:
   x=diff(factor[:,None]*v)
   for size in [1,2]:changes[style,tag,size]=size*x
 stats=[];shift=[];case=[];threshold=[]
 c=np.load(R/'fit0.npz')
 for name in ['plain','stats3','stats4','native','inside','direct']:
  y=(d['c'] if name=='plain' else c['chosen_'+name])[:,[0,2]]
  delta=diff(y);s=sc(delta)
  limits=np.array([o.old.q99(x[cal],g[cal]) for x in s.reshape(len(g),4).T]).reshape(2,2)
  assert np.all(limits>0)
  for mode,h in [('start',[0]),('rolling',[1]),('dual',[0,1])]:
   a=(s[:,h]/limits[h]).max((1,2));joint=o.old.q99(a[cal],g[cal])
   L=np.nextafter(limits[h]*joint,np.inf)
   base=s[:,h]>L;bg=base.any((1,2));budget=rates(bg,cal)
   assert budget<=.01000001
   for j,z in enumerate(h):threshold.append([name,mode,'rolling' if z else 'start',*L[j],budget])
   for sample,w in sets.items():
    no=w&~focus
    stats.append([name,mode,sample,w.sum(),len(np.unique(g[w])),bg[w].sum(),len(np.unique(g[w&bg])),rates(bg,w),rates(bg,no),rates(both(base),w),rates(bg,w&(d['move'][i]|d['move'][i-1]))])
   a0=focus&(offset>=0);a1=a0&(pos<48);neg=both(-delta[:,h].max(3)>L)
   before=focus&(offset<0)
   case.append([name,mode,sum(before),sum(bg&before),sum(neg&before),int(min(offset[neg&a0])) if (neg&a0).any() else None,sum(a1),sum(neg&a1),sum(neg&focus&(pos>=48))])
   for (style,tag,size),x in changes.items():
    target=np.array([k in tag for k in 'TP'])
    results=[]
    for sign in [-1,1]:
     hit=(sign*delta[:,h]+x[:,h]).min(3)>L
     added=~bg&(hit&target).any((1,2));same=~bg&both(hit&target)
     results.append([added,same])
    r,t=np.array(results).mean(0)
    for label in ['first','second']:
     w=sets[label]
     shift.append([name,mode,style,tag,size,label,len(np.unique(g[w])),rates(r,w),rates(t,w)])
 save('watch',stats,'method reference period positions groups confirmed affected background exclude_case both moving')
 save('watch_shift',shift,'method reference shape target size period groups added both_added')
 save('watch_case',case,'method reference before earlier_any earlier_both first_both_minutes remaining both_first both_later')
 save('watch_limits',threshold,'method reference path T P budget')
if __name__=='__main__':main()

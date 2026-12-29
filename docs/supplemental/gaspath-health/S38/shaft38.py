"""Exploratory control correction only for corrected speed. Never reuse evaluation rows for thresholds."""
from joint38 import *
def main():
 a,begin,g=arrays();p=a['p'];s=a['i'];y=a['Y']
 coef=init(a,begin,g,28)[1];raw=statics(a)
 ix=np.flatnonzero((p>0)&(s>=49));cal=p[ix]==1;te=p[ix]==2
 gc=g[ix[cal]];gt=g[ix[te]];rows=[]
 for k in ['plain','shaft','all']:
  def pred(guide):
   v=statics(a,guide)
   base=v[1]@coef[1];other=v[3]@coef[3]
   if k=='all':return other
   if k=='shaft':base[:,1]=other[:,1]
   return base
  origin=pred(0.);c=y-origin
  now=errors(c,begin,g,ix,'previous');old=errors(c,begin,g,ix-1,'previous')
  score=shape(now,old)
  lim=np.array([quantile(v,gc) for v in score[cal].T])
  lim*=quantile((score[cal]/lim).max(1),gc)
  bad=(score>lim).any(1)
  base=bad[te];tgt=means(base,gt);assert means(bad[cal],gc).mean()<.010001
  def rate(v,extra=0):
   hit=0.
   for sg in [-1,1]:
    dx=sg*v+origin-pred(sg*extra)
    test=np.minimum((now[te]+dx[ix[te]])*np.sign(sg*v),(old[te]+dx[ix[te]-1])*np.sign(sg*v))
    hit+=.5*means((~base)&(test>lim).any(1),gt).mean()
   return hit
  coupled=init(a,begin,g,13)[1][2][-1]
  rows.append([k,means(bad[cal],gc).mean(),sum(base),tgt.mean(),sum(tgt>0),*lim,*[rate(v) for v in np.diag([1.,20.,5.])],rate(.2*coupled,.2)])
 table('shaft',rows,'condition calibration count segment affected limit_T limit_N limit_P shift_T shift_N shift_P linked')
if __name__=='__main__':main()

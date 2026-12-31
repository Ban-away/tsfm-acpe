"""Only recompute feasibility and arithmetic from previously published aggregates."""
from pathlib import Path
import csv
D=Path(__file__).resolve().parent
def read(n):
 with (D.parent/(n+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
def select(n,**filters):
 a=[r for r in read(n) if all(r[k]==str(v) for k,v in filters.items())]
 assert len(a)==1
 return a[0]
def check():
 assert __debug__
 counts=[]
 for period,bank in [(1,'fit'),(2,'fit'),(2,'cal'),(2,'static')]:
  c=select('S20/cohort',period=period)
  r=select('S20/support',period=period,bank=bank,channels=3,factor=1)
  n,g=int(c['windows']),int(c['segments'])
  assert n==int(r['windows']) and n>=int(r['one'])>=int(r['three'])>=int(r['five'])
  t,h=int(r['three']),int(r['seg3'])
  counts.append((period,bank,n,g,int(r['one']),t,h,t/n))
  print(period,bank,n,g,int(r['one']),t,h,'%.4f%%'%(100*t/n))
 _,_,n,g,one,t,h,ratio=counts[1]
 assert t==51 and h==8 and n==6290 and g==37
 # Set identity. No performance is inferred from this overlap.
 overlap=t+counts[2][5]-counts[3][5]
 # A pooled bank can also pass with 1+2 donors, so the expression above is a lower bound only.
 b=select('S20/banks',channels=3,factor=1,k=3,comparison='old_recent',bank='fit')
 shared=int(b['windows'])
 assert max(overlap,0)<=shared<=min(t,counts[2][5])
 print('only early, both, only middle, mixed only, none',t-shared,shared,counts[2][5]-shared,shared-overlap,n-counts[3][5])
 assert t<100 and h<10 and h<12
 # Omit plant identifiers. The separate S37 verifier checks field identities.
 for grain,count,filled in [('min',1336136,0),('sec',79830916,52413)]:
  assert sum(r['grain']==grain and [int(r[k]) for k in ('rows','present','nonzero')]==[count,filled,0] for r in read('S37/coverage'))>=2
 L=float(select('S55/limits',model='parallel_pre')['boundT'])
 mu=sum((16*i+8.5)/480 for i in range(30))/30
 assert abs(mu-481/960)<1e-12
 print('ramp, threshold, positive residual needed (deg C)',mu,L,L-mu)
 print('G0a STOP - no G1. G0b physical signal not adjudicated.')
if __name__=='__main__':check()

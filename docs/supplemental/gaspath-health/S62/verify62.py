"""Recompute the decision using only public segment-level errors. Python 3 + numpy."""
from pathlib import Path
import numpy as np,csv,sys,io
D=Path(__file__).resolve().parent
def read(name):
 with (D/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def verify():
 assert __debug__
 a=read("audit")
 assert len(a)==len({r['split'] for r in a})==10
 for r in a:
  assert float(r['fit_segments'])+int(r['held_segments'])==27
  assert float(r['fit_windows'])+int(r['held_windows'])==8719
  assert max(float(r[k]) for k in ('state_error','projection_error'))<1e-7
  assert float(r['min_gap_seconds'])>=0
 s=read('selection')
 assert len(s)==112
 for m in 'QUNL':
  for k in range(4):
   v=[r for r in s if r['model']==m and int(r['fold'])==k]
   assert len(v)==7 and sum(int(r['chosen']) for r in v)==1
   assert min(v,key=lambda r:(float(r['mae']),-float(r['penalty'])))['chosen']=='1'
 data=read('segment_losses')
 assert len(data)==135
 keys=[(k,l) for k,n in enumerate([7,7,6,7]) for l in range(n)]
 fold=np.array([k for k,l in keys])
 scores={}
 for m in 'BQUNL':
  a={(int(r['fold']),int(r['ordinal'])):[float(r['block'+str(j)]) for j in range(1,7)] for r in data if r['model']==m}
  assert sorted(a)==keys
  z=np.array([a[k] for k in keys])
  assert np.isfinite(z).all() and (z>=0).all()
  scores[m]=z.mean(1)
  print(m,round(z.mean(),8),'blocks',z.mean(0).round(6))
 rng=np.random.default_rng(4601)
 ix=rng.integers(0,27,size=(5000,27))
 rows=[];go=True
 for c,m in [('B','Q'),('N','Q'),('L','Q'),('B','U'),('B','N'),('B','L'),('U','Q')]:
  d=scores[c]-scores[m]
  mae=scores[c].mean()
  lo,hi=np.percentile(d[ix].mean(1),[2.5,97.5])
  v=[d[fold==j].mean() for j in range(4)]
  count=sum(x>0 for x in v)
  rate=d.mean()/mae
  if c in 'BNL' and m=='Q':go=go and rate>=.03 and lo>0 and count>=3
  if (c,m)==('B','U'):go=go and d.mean()>0
  rows.append([c,m,mae,scores[m].mean(),d.mean(),lo,hi,rate,count,sum(d>0),*v])
  print(c,m,'%.5f%% %.8f [%.8f, %.8f]'%(100*rate,d.mean(),lo,hi),count,sum(d>0))
 print("Proceed to architecture:",bool(go))
 p=D/'effects.csv'
 fields='control candidate base mae delta lo hi reduction folds groups fold0 fold1 fold2 fold3'.split()
 if '--export' in sys.argv:
  with p.open('x',newline='') as f:
   w=csv.writer(f,lineterminator='\n');w.writerow(fields);w.writerows(rows)
 ref=read("effects")
 assert len(rows)==len(ref)
 for row,r in zip(rows,ref):
  assert [r[k] for k in fields[:2]]==row[:2]
  assert np.allclose([float(r[k]) for k in fields[2:]],row[2:],atol=1.e-12,rtol=0)
if __name__=='__main__':verify()

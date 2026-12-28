"""Aggregate-only regression tests for displayed tables. Run with S32 as the working directory."""
from pathlib import Path
import math,csv,ast
def read(n):
 with Path(n+'.csv').open(encoding='utf8') as f:return list(csv.DictReader(f))
def first(n,**kw):
 rows=[r for r in read(n) if all(r[k]==str(v) for k,v in kw.items())]
 assert len(rows)==1
 return rows[0]
def check():
 root=Path('.')
 files=list(root.glob('*.csv'));assert len(files)==46
 for f in root.glob('*.py'):ast.parse(f.read_bytes())
 for f in files:
  rows=read(f.stem);assert rows
  for r in rows:
   assert None not in r and all(r.values())
   for v in r.values():
    try:x=float(v)
    except ValueError:continue
    assert math.isfinite(x)
 assert sum(int(float(r['above1'])) for r in read('mean'))==210596
 m=first('minute',year=2024)
 assert [int(m[k]) for k in ['loaded','inconsistent','near_seven','also_flat','retained']]==[394096,3494,3481,3467,0]
 for i,arr in enumerate([[[2395,2360,3059],[2397,2361,3072],[2368,2343,3089],[2368,2343,3088]],[[2269,2286,3273],[2270,2285,3303],[2245,2272,3306],[2245,2272,3304]]]):
  for key,vals in zip(['filter','random','prior','shared'],arr):
   actual=[round(float(first('validation',sample=i,method=key,subset=s)['mae'])*10000) for s in ['all','quiet','moving']]
   assert vals==actual,(key,vals,actual)
 for method,expected in [('day',[852,4590,1612]),('plain_10_mean',[1115,10000,6602]),('plain_c25',[960,8833,6113]),('plain_c40',[846,8133,5098]),('plain_c60',[816,7200,4026])]:
  r=first('anchor' if method=='plain_10_mean' else 'bound',method=method,rule='own',onset=12,ramp=0)
  assert [round(float(r[k])*10000) for k in ['background','retention','added']]==expected
 assert all(float(r['maximum_error'])<1e-7 for r in read('stress_check'))
 assert all(float(r['max_error'])<1e-7 for r in read('refit'))
 print('PASS',len(files),'aggregate files, both comparison tables')
if __name__=='__main__':check()

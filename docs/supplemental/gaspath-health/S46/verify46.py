"""Check aggregate tables without access to server-side samples."""
import csv,math
from pathlib import Path
from functools import lru_cache
D=Path(__file__).resolve().parent
@lru_cache(None)
def read(k):
 with (D/(k+'.csv')).open(encoding='utf-8',newline='') as f:
  r=csv.DictReader(f);a=list(r)
  assert a and len(r.fieldnames)==len(set(x.lower() for x in r.fieldnames))
  assert all(None not in t and all(t.values()) for t in a)
  return a
def one(k,**kw):
 a=[t for t in read(k) if all(t[j]==str(v) for j,v in kw.items())]
 assert len(a)==1,(k,kw,len(a))
 return a[0]
def close(x,y,e=2e-9):
 assert math.isclose(float(x),float(y),abs_tol=e,rel_tol=0),(x,y)
def main():
 files=list(D.glob('*.csv'));assert len(files)==22
 for f in files:read(f.stem)
 for t in read('clock'):
  assert int(t['windows'])+int(t['excluded'])==int(t['candidates'])
 for t in read('offset'):
  assert int(t['minimum_gap'])>=100
 for j in [0,1]:
  t=one('core'+str(j));assert float(t['mask_error'])==0 and float(t['change'])>0
  assert max(float(t[k]) for k in ['native_or_mean_error','batch_error'])<.003
  u=one('shift'+str(j));assert max(float(u[k]) for k in ['prior_error','official_error'])<.003
 for t in read('audit'): assert max(float(t[k]) for k in ['limit_error','mean_disagreement'])<1e-7
 for t in read('readcheck'): assert float(t['max_error'])<1e-6
 for t in read('limits'):
  assert float(t['calibration'])<=.010001
  for k in 'NPT':close(t['bound'+k],float(t[k])*float(t['joint']))
 for t in read('attenuation'):
  close(t['average'],sum(float(t['part'+str(i)]) for i in range(1,6))/5)
 for tag in ['original','other']:
  vals={(t['method'],t['phase'],t['subset']):t for t in read(tag)}
  for t in vals.values():
   close(t['risk'],(float(t['speed'])/20+float(t['pressure'])/5+float(t['temp']))/3)
   close(t['risk'],sum(float(t['risk'+str(i)]) for i in range(1,6))/5)
   for k in ['N','P','T','rampN','rampP','rampT']:assert 0<=float(t[k])<=1-float(t['bg'])+1e-9
  for row in read(tag+'_pairs'):
   def v(name):return float(vals[name,row['phase'],row['subset']][row['metric']])
   close(v(row['method'])-v(row['control']),row['delta'])
   assert float(row['lo'])<=float(row['hi'])
  for k in ['common','parallel_rand','parallel_pre','joined_pre']:
   print(tag,k,*(round(float(vals[k,'late',x][y]),6) for x,y in [('all','risk'),('all','risk1'),('active','risk'),('active','bg')]))
 for t in read('carry'):
  if t['update']=='0' and t['aggregation']=='mean':
   q=one('metrics',method=t['method'],regime='allfit',rule='mean',phase=t['phase'],subset=t['subset'])
   for k in ['bg','N','P','T','rampN','rampP','rampT']:close(t[k],q[k])
 print('PASS',len(files),'aggregate tables')
if __name__=='__main__':main()

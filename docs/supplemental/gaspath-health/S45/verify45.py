"""Independent validation of aggregate files and reported comparisons with Python standard library."""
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
 files=list(D.glob('*.csv'));assert len(files)==20
 for f in files:read(f.stem)
 for k in ('frozen0','frozen1'):
  t=one(k);assert int(t['windows'])==55129 and int(t['unique_windows'])==55094
  assert float(t['mask_error'])==0 and max(float(t[u]) for u in ('official_error','solo_error','raw_error'))<.003
 f=read('folds');assert len(f)==5 and sum(int(x['predictwindows']) for x in f)==55129
 assert all(int(x['intersection'])==0 for x in f)
 assert sum(int(t['replicas']) for t in read('check'))==26
 for t in read('check'):assert max(float(t[k]) for k in ('max_bound_error','max_score_error'))<1.e-8
 for k in ('min_seen','max_seen'):close(one('rebuild')[k],1)
 assert float(one('rebuild')['max_error'])<1e-9 and float(one('path_check')['absmax'])<.0002
 for stage,n in zip(('power','point','history','full'),(186,69,42,9)):
  t=one('coverage',phase='late',origin='cal',step=stage,width='1.0000000000',match='in')
  assert int(t['windows'])==n
 for t in read('limits'):
  assert float(t['calibration'])<=.010001
  for j in 'NPT':close(t['bound'+j],float(t[j])*float(t['joint']))
 measures={}
 for t in read('metrics'):
  i=t['phase'],t['subset'],t['method'];assert i not in measures
  measures[i]=t
  close(t['risk'],(float(t['speed'])/20+float(t['pressure'])/5+float(t['temp']))/3)
  for k in ('N','P','T','rampN','rampP','rampT'):
   assert 0<=float(t[k])<=1-float(t['bg'])+1.e-9
  if t['method']=='internal44':
   u=one('original',phase=t['phase'],subset='all' if t['subset']=='active' else t['subset'],method='internal') if t['subset']!='all' else None
   if u is not None:close(u['bg'],t['bg'])
 for row in read('pairs'):
  a,b,k=row['phase'],row['subset'],row['metric']
  def val(n):return float(measures[a,b,n][k])
  v=val('split_pre')-val('raw_pre')-val('split_rand')+val('raw_rand') if row['method']=='interaction' else val(row['method'])-val(row['control'])
  close(v,row['delta']);assert float(row['lo'])<=float(row['hi'])
 for row in read('boundary'):
  a,b,n=row['phase'],row['subset'],row['method']
  k=('ramp' if row['shape']=='ramp' else '')+row['channel']
  t=measures[a,b,n]
  close(row['hit'],t[k]);close(row['hit'],float(row['quiet_hit'])*(1-float(t['bg'])))
  close(row['hit'],float(row['one_direction'])/2+float(row['both_directions']))
  close(row['flat_residual'],float(row['bound'])*(96/72.5 if k.startswith('ramp') else 1))
  assert float(row['q10'])<=float(row['q50'])<=float(row['q90'])
 for t in read('decomposition'):
  close(t['total'],float(t['residual_first'])+float(t['bound_second']))
  close(t['total'],float(t['bound_first'])+float(t['residual_second']))
  close(t['total'],float(t['split_pre'])-float(t['none']))
  for n,k in [('none','fixed_none'),('split_pre','fixed_split')]:
   row=one('swap',phase=t['phase'],subset=t['subset'],limit_source=n)
   close(row[t['metric']],t[k])
 for k in ['none','raw_pre','split_rand','internal44','split_pre']:
  t=measures['late','active',k];assert (t['windows'],t['groups'])==('435','28')
  print(k,*(format(float(t[j]),'.5f') for j in ('risk','speed','pressure','temp','bg','rampN','rampP','rampT')))
 print('PASS',len(files),'tables',len(measures),'metric rows',len(read('pairs')),'paired estimates')
if __name__=='__main__':main()

"""Aggregate-only validation; no data server, model, NumPy or GPU required."""
from pathlib import Path
from statistics import mean
import csv, math
D=Path(__file__).resolve().parent
from functools import lru_cache
@lru_cache(None)
def read(key):
 with (D/(key+'.csv')).open(encoding='utf8',newline='') as f:
  it=csv.DictReader(f); names=it.fieldnames;rows=list(it)
  assert len(names)==len(set(n.lower() for n in names)) and rows
  assert all(None not in z and all(z.values()) for z in rows)
  return rows
def one(key,**select):
 subset=[z for z in read(key) if all(z[k]==str(v) for k,v in select.items())]
 assert len(subset)==1,(key,select,len(subset))
 return subset[0]
def close(a,b,tol=2.e-9):
 assert math.isclose(float(a),float(b),abs_tol=tol,rel_tol=0),(a,b)
def main():
 for f in D.glob('*.csv'):read(f.stem)
 a=one('audit')
 assert tuple(int(a[k]) for k in ('windows','unique','segments','direct_measurements','unmasked'))==(55129,55094,87,15877152,0)
 assert float(a['target_error'])<1e-9 and int(a['gap01'])>0 and int(a['gap12'])>0
 assert sum(int(q['windows']) for q in read('scope') if q['subset']=='all')==55129
 assert not any(float(v['leak']) for v in [one('cache0'),one('cache1')])
 for j,n in enumerate(('speed','pressure','temperature')):
  v=one('choice',channel=n)
  assert int(v['separate'])==0 and int(v['pooled'])==[0,0,6][j] and int(v['shared'])==1
  for direct in ('rise','fall','both'):
   z=one('times',channel=n,direction=direct,phase=0,subset='full')
   P=[q for q in read('profile') if q['direction']==direct and q['channel']==n]
   assert len(P)==61 and min(P,key=lambda x:float(x['loss']))['tau']==z['tau']
   close(min(float(q['loss']) for q in P),z['residual'])
 assert len(read('shape_audit'))==549 and max(float(z['disagreement']) for z in read('shape_audit'))<1.e-9
 w=one('transport',tau=6)
 close(w['inherited_mean'],mean(math.exp(-i/6.) for i in range(1,17)))
 close(w['inherited_end'],math.exp(-16./6))
 assert all(float(z['max_error'])<1e-8 for z in read('state_check'))
 train=read('curves')+read('template_curves')
 fits={(q['method'],q['seed']) for q in train}
 assert len(fits)==50 and len(train)==300
 for m,s in fits:
  curve=[q for q in train if q['method']==m and q['seed']==s]
  assert len(curve)==6 and sum(int(q['selected']) for q in curve)==1
  assert min(curve,key=lambda q:float(q['loss']))['selected']=='1'
 replay=read('replay0')+read('replay1')
 assert len(replay)==50 and {(z['method'],z['seed']) for z in replay}==fits
 assert all(int(z['windows'])==234 and max(float(z[k]) for k in ('speed','pressure','temperature'))<.003 for z in replay)
 hook=read('direct0')+read('direct1')
 assert len(hook)==40 and all(float(z['direct'])<.002 and float(z['cache'])<.003 for z in hook)
 assert sum(int(z['injected']) for z in hook)==25
 for name in ('errors','detection'):
  rows=read(name)
  for target in read(name+'_avg'):
   cols=['method','phase','subset']+(['blocks'] if name=='detection' else [])
   sub=[z for z in rows if all(z[k]==target[k] for k in cols)]
   assert len(sub) in (1,5)
   for k in set(target)-set(cols):close(target[k],mean(float(z[k]) for z in sub))
   if name=='detection' and target['phase']=='cal' and target['subset']=='all':
    assert all(float(z['bg'])<=.0100001 for z in sub)
 for v in read('paired'):
  def get(k):return float(one('errors_avg',phase=v['phase'],subset=v['subset'],method=k)[v['metric']])
  if v['method']=='position_interaction':
   close(v['delta'],get('internal')-get('outside')-get('random')+get('random_out'))
  else:close(v['delta'],get(v['method'])-get(v['control']))
 for q in read('template_pairs'):
  attr={'phase':q['phase'],'subset':q['subset']}
  close(q['delta'],float(one('errors_avg',method=q['method'],**attr)[q['metric']])-float(one('template',method=q['control'],**attr)[q['metric']]))
 for q in read('two_minus_one'):
  def value(h):return float(one('detection_avg',phase='late',subset='active',method=q['method'],blocks=h)[q['metric']])
  close(q['delta'],value(2)-value(1))
 check=read('check_monitor')
 assert len(check)==84 and all(max(float(z['error']),float(z['limit_error']))<1.e-8 and float(z['cal_background'])<=.0100001 for z in check)
 assert len(read('check_omit'))==20 and all(int(z['omissions'])==17 for z in read('check_omit'))
 print('PASS: 55129 windows, 55094 unique starts, 40 primary fits, 10 attribution fits, 50 independent replays, 84 threshold checks.')
if __name__=='__main__':main()

"""Standard-library consistency checks on anonymized aggregate artifacts."""
import csv, math, statistics
from pathlib import Path
from functools import lru_cache
D=Path(__file__).resolve().parent
@lru_cache(None)
def get(k):
 with (D/(k+'.csv')).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def where(k,**q):return [r for r in get(k) if all(r[a]==str(b) for a,b in q.items())]
def one(k,**q):
 rows=where(k,**q);assert len(rows)==1,(k,q,len(rows));return rows[0]
def eq(v,w,eps=1e-8):
 assert math.isclose(float(v),float(w),rel_tol=eps,abs_tol=eps),(v,w)
def main():
 assert [int(u['points']) for u in get('sample')]==[9085,7536,17271,40]
 assert [int(u['groups']) for u in get('sample')]==[28,17,30,3]
 for name in ['train','hour_fit','external_mlp']:
  keys={r['method'] for r in get(name)}
  assert len(keys)==(2 if name=='external_mlp' else 8)
  for key in keys:
   for seed in range(420,425):
    r=where(name,method=key,seed=seed);v=[a for a in r if int(a['selected'])==1]
    assert len(v)==1 and len(r)==(7 if name=='hour_fit' else 6)
    eq(v[0]['validation'],min(float(x['validation']) for x in r))
    if name=='train':assert max(float(v[0][k]) for k in ['initial_error','zero_error'])<1.e-4
 assert len(get('hook'))==5 and len(get('replay_full'))==88
 for name in ['replay_full','replay0','replay1','hook','overlap','rebuild']:
  assert max(float(a['maximum']) for a in get(name))<1e-4
 for fname,ss,pp,focus in [('errors','seeds','paired','dual'),('hour_mae','hour_seeds','hour_pairs','pre')]:
  for r in where(fname,subset='all'):
   a=where(ss,method=r['method']);assert len(a)==int(r['fits']) and int(r['groups'])==30
   for k in 'TNP':
    eq(r[k],statistics.mean(float(u[k]) for u in a))
    eq(r[k],statistics.mean(float(r[k+h]) for h in '136'))
  for r in get(pp):
   s=r['subset'];k=r['metric'];u=one(fname,subset=s,method=focus);v=one(fname,subset=s,method=r['other'])
   eq(float(u[k])-float(v[k]),r['effect'])
   assert int(r['improved'])+int(r['worse'])<=int(r['groups'])
 for k in ['all','moving','extra','cal','other','disjoint','quiet']:
  for key in ['s42','dual','orig','scale','lag_mlp','add_mlp']:
   a,b=[one(n,subset=k,method=key) for n in ['errors','hour_mae']]
   for col in 'TNP':eq(a[col],b[col])
 for j in ['T','N','P']:
  a=one('stress0',method='dual',profile='steady',source=j,hour=6)
  assert float(a['max_deviation'])<1.e-4
  eq(a['gain'],1,1.e-5)
 for k in ['update','persistence','hour_hold']:
  for r in get(k):eq(r['wrong'],(float(r['missed'])+float(r['false_hold']))/float(r['points']))
 for k,n,c,h in [('first',26,6,3),('all',399,325,318),('first_other',24,5,2),('other',110,47,40),('extra',18,18,18)]:
  r=one('duration',sample=k)
  assert [int(r[i]) for i in ('count','endpoint','halves')]==[n,c,h]
  for v in where('update',subset=k,observed_hours=0):
   f=one('hour_hold',subset=k,method=v['method'])
   for col in ['wrong','missed','false_hold','missed_continuous']:eq(f[col],v[col])
 assert [int(v['held']) for v in where('hourly',sample='first')]==[18,11,9,8,6,6]
 for i,m,f in [(0,.6,11.2),(3,3,3.8),(5,1,1)]:
  a=one('update',subset='first',observed_hours=i,method='pre')
  eq(a['missed'],m);eq(a['false_hold'],f)
 for k,n in [('original',325),('alternate',323)]:
  a=one('order_calibration',order=k);eq(a['confirmed'],399);eq(a['endpoint'],n);eq(a['added'],0);eq(a['lost'],0)
 assert max(float(r['algebra']) for r in get('order'))<1e-9
 print('PASS: 78 segments, 33932 decisions, 80 structure fits, 10 MLP fits, 88 fresh replay rows, 5 direct hooks.')
if __name__=='__main__':main()

"""Offline checks of anonymized summary files. No model, measurements or network needed."""
import csv, math, statistics
from pathlib import Path
D=Path(__file__).resolve().parent
def rows(stem,**q):
 with (D/(stem+'.csv')).open(encoding='utf-8',newline='') as f:
  return [r for r in csv.DictReader(f) if all(r[k]==str(v) for k,v in q.items())]
def row(stem,**q):
 v=rows(stem,**q);assert len(v)==1,(stem,q,len(v));return v[0]
def equal(x,y):
 assert math.isclose(float(x),float(y),abs_tol=1e-8),(x,y)
def main():
 assert [int(r['groups']) for r in rows('sample')]==[28,17,30]
 assert [int(r['windows']) for r in rows('sample')]==[9085,7536,17271]
 assert len(rows('audit'))==16 and max(float(v['maximum_error']) for v in rows('audit'))<1e-7
 for k in [0,1]:
  v=rows('checks'+str(k))[0];assert float(v['reconstruction'])<1e-4
  assert float(v['isolated_state'])==float(v['isolated_output'])==0
 for r in rows('robust',subset='all'):
  key=r['method'];seeds=rows('five_seeds',method=key)
  assert len(seeds)==int(r['fits'])
  if len(seeds)==5:
   for s in range(420,425):
    a=rows('replica',seed=s,method=key)
    assert len(a)==5 and sum(float(t['chosen']) for t in a)==1
    equal(min(a,key=lambda u:float(u['score']))['chosen'],1)
  for k in 'TNP':
   equal(r[k],statistics.mean(float(s[k]) for s in seeds))
   equal(r[k],statistics.mean(float(r[k+h]) for h in '136'))
 for r in rows('blocks'):
  q=dict(subset=r['subset']);k=r['metric']
  a=row('robust',method='pre_self',**q);b=row('robust',method=r['other'],**q)
  equal(r['effect'],float(a[k])-float(b[k]))
  assert int(r['improved'])+int(r['worse'])<=int(r['groups'])
 for fname in ['persistence','level_hold']:
  for r in rows(fname):
   n=int(r['points']);assert int(r['ended'])+int(r['sustained'])==n
   equal(r['wrong'],(float(r['missed'])+float(r['false_hold']))/n)
 for sub,n,t in [('all',399,325),('first',26,6),('other',110,47),('first_other',24,5)]:
  q=row('support',channel='union',subset=sub);equal(q['observed'],n);equal(q['stays6'],t)
  for name,other in [('full','ridge_full'),('native','native'),('self','pre_self'),('recent','recent3')]:
   a=row('level_hold',subset=sub,hour=6,method=name);b=row('persistence',subset=sub,channel='union',method=other,hour=6)
   equal(a['wrong'],b['wrong'])
  for name in ['self','self_gain']:
   a=row('level_hold',subset=sub,hour=6,method=name)
   b=rows('level_seeds',subset=sub,method=name);assert len(b)==5
   for k in ['missed','false_hold','wrong']:equal(a[k],statistics.mean(float(r[k]) for r in b))
 for name,miss,fp in [('full',3,2),('unit',2,7),('diagonal',3,2),('only',1,8),('self',3,4.2),('self_gain',3,.8)]:
  q=row('level_hold',subset='first',method=name,hour=6);equal(q['missed'],miss);equal(q['false_hold'],fp)
 assert sorted((int(r['positions']),int(r['repeats'])) for r in rows('calibration_levels',complete=0))==[(340,16),(1983,1)]
 for k in 'TNP':
  for h in [1,3,6]:
   equal(row('transfer',hour=h,target=k)[k],row('affine',hour=h,offset=k,method='ridge_full')['retained'])
 assert len(rows('replica'))==150
 print('PASS S42: 75 segments, 33892 positions, 30 five-seed fits, 399 confirmations, 26 spells.')
if __name__=='__main__':main()

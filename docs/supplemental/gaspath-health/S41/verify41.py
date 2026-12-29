"""Offline numerical cross-table checks. Does not require company traces or GPU."""
from pathlib import Path
import csv,math
D=Path(__file__).resolve().parent
def read(k):
 with (D/(k+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
def one(k,**kw):
 row,=[r for r in read(k) if all(r[j]==str(e) for j,e in kw.items())]
 return row
def n(d,k):return float(d[k])
def eq(x,y):assert abs(x-y)<1e-6,(x,y)
for key in ('pressure','shaft','temperature','corr_T','corr_P','corr_N','fuel'):
 rows=[one('phases',left=a,right=b) for a,b in [('early','rise'),('rise','plateau'),('plateau','after')]]
 eq(sum(n(v,key) for v in rows),n(one('phases',left='early',right='after'),key))
assert all(n(row,'increasing')==5 for row in read('rise') if row['channel']!='F')
assert len(read('contrast'))==4
for row in read('contrast'):
 assert n(row,'down')==8 and n(row,'upstream')>0 and n(row,'downstream')<0 and n(row,'volume')<0 and n(row,'given')==0
assert n(one('allcenters',sample='all',minimum=0),'windows')==1051257
for s,t in [('all',0),('from50',50),('from100',100)]:
 a=one('allcenters',sample='disjoint',minimum=t);b=one('events',setpoint='same',size=s)
 for k,j in [('windows','slices'),('groups','groups'),('both','both_large')]:eq(n(a,k),n(b,j))
assert n(one('match',range='near',direction='decrease100'),'windows')==0
assert n(one('slow',criterion='constant',range='all'),'simultaneous')==0
for c in '01':
 r,=read('embed'+c)
 assert n(r,'windows')==35917 and max(n(r,k) for k in ('flat','offset','batch','all_native'))<3.e-5
 for v in read('stress'+c):
  if v['minutes']=='64':assert n(v,'worst_change')<1.e-5
 for v in read('fit'+c):
  if v['selection']=='chosen':
   for k in 'TNP':
    grid=[n(u,k) for u in read('grid'+c) if u['method']==v['method']]
    eq(n(v,k),min(grid))
for r in read('limits'):
 assert n(r,'budget')<=.01000001
 a=one('errors',selection=r['selection'],method=r['method'],subset='all')
 for j in ['joint','TP','add_T','add_P']:eq(n(a,j),n(r,j))
 assert n(a,'total')==16611
for row in read('audit'):
 assert n(row,'max_diff')<1.e-8 and n(row,'replayed')==20
 assert n(row,'first_down')==55
 w=one('watch',method='plain',reference=row['mode'],period='full')
 eq(n(row,'equal'),n(w,'background'));eq(n(row,'count'),n(w,'confirmed'))
 v=one('watch_shift',method='plain',reference=row['mode'],period='second',shape='ramp',target='TP',size=2)
 eq(n(row,'shift_day2'),n(v,'added'))
 assert n(v,'groups')==26
assert n(one('audit',mode='start'),'earlier_up')==13
assert all(n(z,'budget')<=.01000001 for z in read('watch_limits'))
print('S41 passed: physical contrasts, 2 backbones, forward selection, 20 readouts, joint budgets, shift replay')

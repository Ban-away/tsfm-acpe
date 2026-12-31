"""Checks of aggregate counts and decisions. No site records required."""
from pathlib import Path
import csv
D=Path(__file__).resolve().parent
def row(name,**conditions):
 with (D/(name+'.csv')).open() as f:
  rows=[r for r in csv.DictReader(f) if all(r[k]==str(v) for k,v in conditions.items())]
 assert len(rows)==1
 return {k:float(v) for k,v in rows[0].items() if v and v[0] in '-0123456789'}
def main():
 assert __debug__
 review=row('review')
 assert review['windows']==10705 and max(review['summary_difference'],review['design_difference'])<1e-7
 def scope(k):return row('coverage',scope=k)
 a,b,c,d=[scope(k) for k in ('direct','transfer','overlap','new')]
 assert a['windows']==51 and a['eligible_segments']==3 and a['eligible_months']==0
 assert b['windows']==c['windows']+d['windows'] and b['eligible_segments']==4
 assert a['windows']+d['windows']==71
 for i in (0,1):
  u=row('domain',period=i)
  assert u['windows']==sum(u[x] for x in ['power_only_lacking','env_only_lacking','both_lacking','no_joint_despite_both','joint'])
  assert u['environment_support']-u['power_only_lacking']==u['power_support']-u['env_only_lacking']==u['joint']+u['no_joint_despite_both']
  if i==0:assert u['environment_support']==scope('without_power')['windows'] and u['joint']==a['windows']
 for phase in (1,2):
  assert row('noise',phase=phase,target='Mean exhaust (C)')['groups']==scope('direct' if phase==2 else 'check')['eligible_segments']
 for s in ['eligible','all']:
  def r(k,m):return row('retention',scope=s,case=k,method=m)['average']
  for m in ('early_extrapolation','recent','transfer'):
   assert abs(1-r('after',m))<1e-8
  assert abs(r('before','recent'))<1e-8 and abs(1-r('before','transfer'))<1e-8
  e=row('errors',scope=s,method='recent')['mae']
  q=row('errors',scope=s,method='transfer')['mae']
  p=row('paired',scope=s)
  assert abs(q-e-p['delta'])<1e-10 and abs(q/e-1-p['relative'])<1e-10
  print(s,'change %',100*p['relative'],'ramp retained %',100*r('ramp','recent'),100*r('ramp','transfer'))
  if s=='eligible':
   tests=[b['windows']>=6290*.5,b['eligible_segments']>=12,b['eligible_months']>=6,b['span_days']>=180,
          min(r(k,'transfer') for k in ('before','ramp'))>=.9,p['relative']<=.10,c['eligible_segments']>=12]
   print('support, segments, months, span, retention, error, overlap',tests)
   assert not all(tests)
 print('G1 remains on hold')
if __name__=='__main__':main()

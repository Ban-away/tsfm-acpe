"""Offline aggregate validation. Python standard library only."""
from pathlib import Path
import csv,math
root=Path(__file__).resolve().parent
def read(k):
 with (root/(k+'.csv')).open(encoding='utf-8') as f:return list(csv.DictReader(f))
def one(k,**kw):
 r,=[r for r in read(k) if all(r[i]==str(s) for i,s in kw.items())]
 return {j:float(v) for j,v in r.items() if v.replace('.','').replace('-','').replace('+','').replace('e','').isdigit()}
def close(a,b):assert abs(a-b)<1.e-8,(a,b)
for phase in (1,2):
 a=one('audit',phase=phase)
 q=dict(phase=phase,measure='either')
 s=one('scope',**q);z=one('origin',**q);g=one('spells',**q,allowance=0)
 assert a['positions']==s['positions']==z['positions']==(7162 if phase==1 else 16611)
 assert a['previous']==s['confirmed']==z['previous'] and a['local']==z['local']
 assert a['runs']==g['runs'] and a['boundary']==z['boundary_only']+z['both']
 assert a['affected']==s['affected'] and a['overlap']==z['common']
 close(a['equal'],s['equal'])
 assert a['previous']==z['combined']+z['both']+z['local_only']+z['boundary_only']
 for h in (3,6,12):
  b=one('admission',phase=phase,hours=h)
  assert b['head_change']==b['case_head_change']==phase-1
  assert b['local_confirm_on_head_change']==a['local']
assert (a['previous'],a['runs'],a['boundary'],a['focus'],a['overlap'])==(3022,96,3010,267,0)
assert (g['runs48'],g['count48'],s['top3'])==(9,2434,2821)
assert one('scope',phase=2,measure='temperature')['confirmed']+one('scope',phase=2,measure='pressure')['confirmed']-3022==197
c=one('check')
assert c['blocks']==35917 and c['probes_down']==8 and c['max_fit']<1.e-7
assert (c['before'],c['after'],c['mixed'])==(26,21,1)
for i,k in [('first6',268),('last6',0),('previous',0),('day',267)]:
 r=one('focus',ref=i);assert r['eligible']==268 and k==r['both_down']==r['either']
for r in read('shift'):
 t=int(r['onset_h'])/24
 close(float(r['gap_retained']),1-t);close(float(r['first_day_retained']),2*t);close(float(r['local_retained']),t)
for prefix,count in [('',3),('extend_',6),('branch_',14),('forced_',14)]:
 for r in read(prefix+'models'):
  if r['mode']=='reset':assert float(r['calibration'])<=.01000001
  assert int(r['focus'])+int(r['elsewhere'])==int(r['local'])
 for tag in ('all','moving'):
  o=one(prefix+'disagree',mode='reset',method='middle',other='native',sample=tag)
  for k,j in [('native','other_only'),('middle','method_only')]:
   d=one(prefix+'models',mode='reset',method=k)
   assert o['both']+o[j]==d['confirmed' if tag=='all' else 'moving_confirmed']
  if tag=='all':assert o['method_only']+o['other_only']==count
 u=one(prefix+'models',mode='reset',method='middle');v=one(prefix+'models',mode='reset',method='native')
 p=one(prefix+'paired',mode='reset',method='middle',other='native',metric='add_P')
 close(p['effect'],u['add_P']-v['add_P'])
for key in ('readout0','readout1'):
 for r in read(key):assert max(float(r['err_'+j]) for j in 'TNP')<1.e-8
print('S40 verified: 35917 windows, 16611 later decisions, 3022 vs 267, 4 readout settings, 15 independent checks')

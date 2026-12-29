"""Portable check of anonymous aggregates. Raw replay and independent fits require the protected archive."""
import csv,math
from pathlib import Path
D=Path(__file__).parent
def read(k):
 with (D/(k+'.csv')).open(encoding='utf8',newline='') as f:rows=list(csv.DictReader(f))
 assert rows and all(v and v.lower() not in ('nan','inf','-inf') for r in rows for v in r.values())
 return rows
def pick(k,**kwargs):
 rows=[r for r in read(k) if all(r[a]==str(b) for a,b in kwargs.items())]
 assert len(rows)==1,(k,kwargs)
 return rows[0]
def eq(a,b):return math.isclose(float(a),float(b),abs_tol=1e-8)
def main():
 files=list(D.glob('*.csv'));assert len(files)==16
 for f in files:read(f.stem)
 assert pick('coverage',grain='min',field='P13')['present']=='0'
 assert pick('coverage',grain='sec',field='P13')['nonzero']=='0'
 for phase,n in enumerate((8350,7651,17085)):
  s=pick('scope',phase=phase,subset='all')
  assert int(s['valid'])==n and float(s['cpu_error'])<1e-8
  for h in (1,8):
   k=dict(phase=phase,subset='moving',difference=h,speed='corrected')
   r=pick('peak',**k)
   assert r['simultaneous']==r['groups'] and r['fit_lag']==r['best_lag']=='0'
   assert eq(r['fit_value'],pick('timing',lag=0,**k)['mean'])
 assert len(read('timing'))==3*3*4*25
 for n in [5,10,15,20,30,40]:
  q=lambda a,b:float(pick('cross',estimate=a,limits=b,amplitude=n)['added'])
  a=q('plain','plain');b=q('shaft','shaft')
  delta=lambda k:float(pick('contrast',amplitude=n,contrast=k)['delta'])
  assert eq(b-a,delta('total')) and eq(delta('total'),delta('estimate_mean')+delta('threshold_mean'))
 for r in read('budget'):
  assert float(r['calibration'])<=.01000001 and eq(r['background'],float(r['other'])+float(r['exclusive']))
  if r['rule']=='union':
   for i,k in enumerate(['added','linked']):
    v=pick('audit',model=r['model'],linked=i)
    assert eq(r[k],v['rate']) and float(v['error'])<1.e-8 and eq(r['limit'],v['limit'])
 for r in read('drop'):assert int(r['available'])==17
 assert eq(pick('coupled',estimate='shaft',multiplier=0)['same_direction'],pick('cross',estimate='shaft',limits='shaft',amplitude=20)['added'])
 v=pick('observed',period='later',same=0,minimum_days=30,subset='band')
 assert (v['pairs'],v['opposite'],v['groups'],v['largest'])==('62','57','9','25')
 print('S39 cross-checks passed on',len(files),'aggregate files.')
if __name__=='__main__':main()

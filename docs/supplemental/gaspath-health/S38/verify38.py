"""Portable checks on the aggregate report. Raw-data replay is audit38.py."""
from pathlib import Path
import csv,math
D=Path(__file__).parent
def rows(name):
 with (D/(name+'.csv')).open(encoding='utf8',newline='') as f:
  out=list(csv.DictReader(f))
 assert out and all(all(v and v.lower() not in ('nan','inf','-inf') for v in r.values()) for r in out)
 return out
def item(name,**kw):
 x=[r for r in rows(name) if all(r[k]==str(v) for k,v in kw.items())]
 assert len(x)==1,(name,kw)
 return x[0]
def close(x,y):return math.isclose(float(x),float(y),rel_tol=1e-7,abs_tol=1e-9)
def main():
 checks=sorted(D.glob('*.csv'))
 for c in checks:rows(c.stem)
 assert len(checks)>=35
 assert [(int(r['groups']),int(r['windows'])) for r in rows('sample')]==[(28,9841),(17,7995),(30,18081)]
 for c in D.glob('check*.csv'):
  for r in rows(c.stem):
   assert max(float(r[k]) for k in ('constant','zero_level','isolation','native'))<2e-5
   assert float(r['change'])>0
 for i in '01':
  for k in ['grid','cv']:
   a=rows(k+i)
   for m in {r['method'] for r in a}:
    table=[r for r in a if r['method']==m]
    for col in 'TNP':
     chosen=[r for r in table if r['select_'+col]=='1']
     assert len(chosen)==1 and close(chosen[0][col],min(float(b[col]) for b in table))
 z=item('narrow',minimum_days=30,same=0,degrees=.05)
 assert z['groups']=='40' and z['pairs']=='1764' and close(z['T'],z['before_T'])
 for method,T,C in [('quadratic',2.3060,.9409),('native',3.0723,1.6643),('middle',3.0718,1.6639),('outside',3.0715,1.6642),('random_middle',3.0121,1.6380)]:
  for ref,value in [('previous',T),('current',C)]:
   z=item('errors',grid='initial',method=method,reference=ref,sample='after')
   assert int(z['windows'])==16641 and round(float(z['T']),4)==value
 pair=item('paired',grid='initial',model='middle',comparator='native',reference='previous',sample='after',target='T')
 assert pair['better']=='17' and float(pair['lower'])<0<float(pair['upper'])
 for label,method,name,num in [('plain_three','quadratic_none','plain',3091),('corrected_three','vquadratic_none','all',5221)]:
  cpu=item('cpu',method=label)
  split=item('split',method=method,reference='previous')
  for col in 'TNP':assert close(cpu[col],split[col])
  j=item('joint',method=label)
  sh=item('shaft',condition=name)
  v=item('transfer',phase=2,target='any',method=label)
  assert int(j['count'])==int(cpu['count'])==int(v['flagged'])==int(sh['count'])==num
  assert close(v['previous'],j['segment']) and close(cpu['segment'],j['segment']) and close(float(v['lost'])+float(v['shared']),v['previous'])
  assert close(sh['segment'],j['segment']) and float(j['calibration_rate'])<=.01
  for k in ['shift_T','shift_N','shift_P']:assert close(sh[k],j[k])
 for row in rows('ridge'):assert float(row['maximum_error'])<1e-6
 for row in rows('offsets'):assert max(float(row[c]) for c in ['one_segment_error','shared_offset_error'])<1.e-8
 sh=item('shaft',condition='shaft')
 assert sh['count']=='3263' and float(sh['calibration'])<=.01 and round(float(sh['shift_N'])*100,2)==70.74
 print('Passed S38 aggregate checks,',len(checks),'CSV files.')
if __name__=='__main__':main()

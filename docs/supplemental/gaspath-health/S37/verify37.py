"""Verify the published aggregates, without the protected data archive."""
import csv
from pathlib import Path
D=Path(__file__).resolve().parent
def get(k):
 with (D/(k+'.csv')).open(encoding='utf8',newline='') as f:
  rows=list(csv.DictReader(f))
 assert rows and all(all(v is not None and v!='' for v in r.values()) for r in rows)
 return rows
def select(k,**kw):
 rows=[r for r in get(k) if all(r[t]==str(v) for t,v in kw.items())]
 assert len(rows)==1
 return rows[0]
def main():
 c=get('coverage')
 assert len(c)==30
 for field in ['P51','P428','P434','P435','P440']:
  for grain,n,filled in [('min',1336136,0),('sec',79830916,52413)]:
   q=select('coverage',grain=grain,field=field)
   assert [int(q[v]) for v in ['rows','present','nonzero']]==[n,filled,0]
 a=get('availability')
 assert [int(r['groups']) for r in a]==[28,17,30]
 assert [int(r['windows']) for r in a]==[9100,7945,17899]
 for r in a:assert sum(int(r[k]) for k in ['aligned','lag20','lag40'])==int(r['windows'])
 assert int(a[2]['later_selection'])==16176 and int(a[2]['max_delay'])==1600
 v=get('translation')[0]
 assert int(v['windows'])==sum(int(r['windows']) for r in a)==34944
 assert max(float(z) for t,z in v.items() if t!='windows')<1e-9
 for key,name,n,p,q in [('recalculated','all',17899,91,241),('recalculated','strong',435,56,6),('clock','all',17914,36,177),('clock','strong',173,23,2),('clock','disjoint',10281,20,105),('clock','disjoint_strong',89,12,1)]:
  for rule,m in [('fixed',p),('condition',q)]:
   r=select(key,subset=name,rule=rule)
   assert int(r['windows'])==n and int(r['alarms'])==m and abs(float(r['pooled'])-m/n)<1e-9
   assert 0<=float(r['segment'])<=1
   if key=='clock':assert float(r['prediction_error'])<1e-7 and float(r['scale_error'])<1e-6
 for mode,k,n,g,u,t in [('same',7,3396,26,10,-.07),('different',7,2219,36,18,.01),('same',30,142,1,0,-.61),('different',30,4041,65,44,1.37)]:
  r=select('horizon',pairing=mode,min_day=k)
  assert [int(r[s]) for s in ['used_pairs','groups','T_up']]==[n,g,u]
  assert round(float(r['median_T']),2)==t
  if (mode=='same')==(k==7):
   b=select('balance',pairing=mode,tolerance='1.000000000',signal='T')
   assert b['median']==r['median_T'] and b['median_abs']==r['median_abs_T']
   assert select('matches',pairing=mode,tolerance='1.000000000')['used_pairs']==r['used_pairs']
 assert (r['all_up'],r['eight_up_CP_down_F_up'])==('9','2')
 for r in get('reuse'):
  if r['subset']=='disjoint':assert int(r['segments'])==2*int(r['groups'])
 r=select('reuse',subset='disjoint',tolerance='1.000000000')
 assert r['groups']=='15' and r['temperature_positive']=='10' and round(float(r['median_T']),2)==1.17
 assert [r['evaluation'] for r in get('events')]==['0','0','0']
 print('S37 aggregate checks passed: 10 files. No raw-data or event adjudication performed by this verifier.')
if __name__=='__main__':main()

"""Check aggregate tables without access to server-side samples."""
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
 for f in D.glob('*.csv'):read(f.stem)
 for x,n in [('metrics',768),('contrast',2990),('heads',20),('thresholds',21),('limits',21),('reproduction',12),('replay',30),('intervals',6),('monitor',92)]:
  assert len(read(x))==n,(x,len(read(x)))
 for r in read('intervals'):
  assert int(r['comparisons'])==23 and float(r['max_error'])<1.e-8
  t=one('metrics',method='parallel_pre',sample=r['sample'],phase='late',subset=r['subset'])
  for j in ('windows','groups'):assert r[j]==t[j]
 for t in read('sanity'):
  assert t['intersection']=='0' and float(t['future_error'])==0 and float(t['map_error'])<1.e-8
  assert float(t['path_error'])<.001
 folds=read('sanity')
 assert len(folds)==5 and sum(int(t['predict_windows']) for t in folds[:4])==8719
 assert sum(int(t['predict_windows']) for t in folds)==34475
 for s in ['123','789']:
  assert sum(int(x['windows']) for x in read('rand'+s))==52315
  assert max(float(x['batch_error']) for x in read('rand'+s))<.003
 for k in ['tcn','gru']:
  for s in ['42','123','789']:
   logs=read(k+s)
   assert len(logs)==5 and sum(int(t['predict_windows']) for t in logs)==34475
   for r in logs:
    assert all(math.isfinite(float(r[n])) for n in ('loss0','loss20'))
    u=one('replay',model=k,seed=s,fold=r['fold'])
    close(r['loss0'],u['loss0']);close(r['loss20'],u['loss20'])
    assert max(float(u['max_error']),float(u['alternate_error']))<.002
    for name in ('train_groups','train_windows','predict_windows','predict_groups'):
     assert r[name]==one('sanity',fold=r['fold'])[name]
 for r in read('stage'):
  a=one('tcn'+r['seed'],fold=r['fold'])
  close(r['loss0'],a['loss0']);close(r['loss20'],a['loss20'])
 for x in read('timing'):
  if x['variant']=='2':assert float(x['forward_error'])<1.e-5 and float(x['gradient_error'])<1.e-6
 for t in read('limits'):
  assert float(t['calibration'])<=.010001
  for j in 'NPT':close(t['bound'+j],float(t[j])*float(t['joint']))
 for f in ['reproduction','heads']:
  assert max(float(t['max_error']) for t in read(f))<1e-7
 for t in read('thresholds'):
  assert float(t['max_threshold_error'])<1.e-7 and float(t['max_score_error'])<1.e-8
 rows=read('metrics');meas={}
 for t in rows:
  key=t['method'],t['sample'],t['phase'],t['subset'];assert key not in meas
  meas[key]=t
  for i in ['','1','2','3','4','5']:
   close(t['risk'+i],(float(t['speed'+i])/20+float(t['pressure'+i])/5+float(t['temp'+i]))/3)
  close(t['risk'],sum(float(t['risk'+str(j)]) for j in range(1,6))/5)
  for k in ('N','P','T','rampN','rampP','rampT'): assert 0<=float(t[k])<=1-float(t['bg'])+1e-9
 for (name,*sl),v in meas.items():
  if name.endswith('_mean'):
   for m in ['risk','risk1','temp','bg','rampN','rampP','rampT']:
    close(v[m],sum(float(meas[name.split('_')[0]+str(s),*sl][m]) for s in (42,123,789))/3)
 records=read('contrast')
 for t in records:
  s=(t['sample'],t['phase'],t['subset'])
  av=meas['parallel_pre',*s];bv=meas[t['control'],*s]
  k=t['metric']
  close(t['candidate'],av[k]);close(t['baseline'],bv[k]);close(t['delta'],float(av[k])-float(bv[k]))
  assert float(t['lo'])<=float(t['hi'])
  if k in ['risk','risk1']:close(t['relative_reduction'],1-float(av[k])/float(bv[k]),1e-7)
 for t in read('monitor'):
  s=(t['sample'],t['phase'],t['subset'])
  av=meas['parallel_pre',*s];bv=meas[t['control'],*s]
  for k in ['bg','N','P','T','rampN','rampP','rampT']:
   close(t['delta_bg' if k=='bg' else 'd'+k],float(av[k])-float(bv[k]))
 controls=['common','history','last','tail']+[a+b for a in ('rand','tcn','gru') for b in ('_mean','_ensemble')]
 for subset,metric in [('all','risk1'),('active','risk'),('all','risk')]:
  for sample in ['original','other']:
   tab={t['control']:t for t in records if t['sample']==sample and t['phase']=='late' and t['subset']==subset and t['metric']==metric}
   assert len(tab)==23 and set(controls)<=set(tab)
   miss=[k for k in controls if float(tab[k]['relative_reduction'])<.03 or float(tab[k]['hi'])>=0]
   reverse=[k+str(s) for k in ('rand','tcn','gru') for s in (42,123,789) if float(tab[k+str(s)]['delta'])>=0]
   print(sample,subset,metric,'failed',miss,'opposite/tied',reverse)
 for sample in ['original','other']:
  for subset in ['all','active']:
   passes=[]
   for k in controls:
    t=one('monitor',sample=sample,subset=subset,phase='late',control=k)
    if float(t['delta_bg'])<=0 and all(float(t['d'+j])>=0 for j in ['N','P','T','rampN','rampP','rampT']):passes.append(k)
   print(sample,subset,'monitoring non-deterioration',len(passes),'of',len(controls))
 print('PASS arithmetic checks',len(rows),'metric rows',len(records),'paired contrasts')
if __name__=='__main__':main()

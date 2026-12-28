"""Aggregate-only offline checks. Run after generating all CSV tables."""
from pathlib import Path
import pandas as pd
import numpy as np
p=Path(__file__).parent
def read(n):return pd.read_csv(p/(n+'.csv'))
def check():
 tables={f.stem:read(f.stem) for f in p.glob('*.csv')}
 for k,x in tables.items():
  assert len(x) and not x.isna().any().any() and np.isfinite(x.select_dtypes('number')).all().all(),k
 for card in ('0','1'):
  tr=read('train'+card)
  assert len(tr)==21 and not tr.duplicated(['method','seed']).any()
  assert set(tr.seed)=={42,123,789} and (tr.steps==650).all()
  assert (tr[['observation_leak','later_leak']]==0).all().all()
  a=read('cache'+card)
  assert len(a)==2 and a.prior_error.max()<8.e-6 and a.ff_error.max()<5.e-6 and a.leak.max()==0
  b=read('raw'+card)
  assert (b.windows==148).all() and b.prediction_check.max()<1e-4 and b.target_check.max()<1e-8
  c=read('paircheck'+card)
  assert c.offset.max()<1.e-4 and c.leak.max()<1.e-4
 z=read('coverage').iloc[0]
 assert z.qualified-z.shared+16513==34737 and z.disjoint==16313
 s=read('score')
 assert s.calibration.max()<=.01000001
 assert np.allclose((s.plus+s.minus)/2,s.detection) and np.allclose(s.either+s.both,s.plus+s.minus)
 assert np.allclose(s.query("cohort=='late' and method=='fixed'").both,0)
 r=read('resolution')
 assert np.allclose(r.both+r.unresolved+r.background,1)
 assert np.allclose(r.zero_blind+r.dependent+r.separated,1)
 assert np.allclose(r.conflict+r.compatible_alert,r.background)
 assert (r.covered_separated<=r.both+1.e-9).all()
 # The main score table only has the primary cohorts for external and standalone.
 comparable=r[r.cohort.isin(['cal','late','separate'])|~r.method.isin(['external','standalone'])]
 for table in (comparable,read('controls').query("scale=='native'").assign(cohort='late')):
  keys=['path','method','cohort'];j=s.merge(table,on=keys,validate='1:1')
  assert len(j)==len(table)
  for col in ('both','background'):assert np.allclose(j[col+'_x'],j[col+'_y'])
 assert np.allclose(read('agreement')[['shared','p_only','m_only','neither']].sum(axis=1),1)
 a=read('anchor')
 assert np.allclose(a.query("method=='increment'").both,0)
 paired=read('pairlevel')
 assert len(paired)==8 and (paired.points==17598).all() and (paired.groups==38).all()
 assert paired.calibration.max()<=.01000001 and not paired[['exchange_err','shift_err']].values.any()
 assert sum(read('paircheck'+card).new.sum() for card in ('0','1'))+17607==read('support').supported.sum()*2
 slope=read('slope')
 assert slope.max_error.max()<1.e-7 and np.allclose(slope.query("profile=='flat_all'").detection,0)
 for m in ['thermal','linear']:
  v=slope[(slope.profile=='flat_current')&(slope.amplitude==2)&(slope.method==m)]
  assert np.allclose(v.both,paired[paired.method==m].both)
  q=slope[(slope.profile=='per_hour')&(slope.amplitude==2)&(slope.method==m)]
  assert np.allclose(q.effective,2*320/3600) and q.both.max()==0
 print('PASS',len(tables),'tables, 42 training records, 34737 windows, 34855 pairs')
if __name__=='__main__':check()

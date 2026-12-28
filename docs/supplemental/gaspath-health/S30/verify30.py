"""Anonymous export checks. Requires numpy/pandas; no source observations."""
from pathlib import Path
import numpy as np,pandas as pd
p=Path(__file__).resolve().parent
def read(n):return pd.read_csv(p/(n+'.csv'))
def parts(key):return pd.concat([read(key+str(i)) for i in [0,1]],ignore_index=True)
def same(a,b,t=2.e-8):np.testing.assert_allclose(np.asarray(a,float),np.asarray(b,float),rtol=0,atol=t)
def main():
 files=list(p.glob('*.csv'))
 assert len(files)==41
 for f in files:
  a=read(f.stem)
  assert len(a) and not a.isnull().any().any() and np.isfinite(a.select_dtypes('number')).all().all(),f
 c=read('cohort');assert c.endpoints.sum()==35917 and c.runs.tolist()==[28,17,30] and c.consecutive.tolist()==[8469,7162,16611]
 assert c.input_diff.max()<1.e-7 and c.reference_diff.max()<1.e-7
 tasks=set()
 for key,n,steps in [('train',7,600),('extra',5,480),('fitseconds',4,500)]:
  a=parts(key)
  assert len(a)==3*n and a.method.nunique()==n and a.steps.eq(steps).all()
  for name,g in a.groupby('method'):
   assert set(g.seed)=={42,123,789}
   tasks.update((name,v) for v in g.seed)
 assert len(tasks)==48
 a=parts('train').query("method!='free'")
 assert a.span.max()<.20001 and a.sum_error.max()<1.e-5 and a.trend_error.max()<1.e-5
 a=parts('extra').query("method in ('odd','oddrandom','smallnet')")
 assert a.zero_error.max()<1.e-5 and a.odd_error.max()<1.e-5
 assert parts('fitseconds').query("method=='paired'").zero_error.max()<1.e-5
 a=parts('probe')
 assert len(a)==6 and a.groupby('seed').points.sum().eq(3970).all() and a.withdrawal.max()<=.4001
 assert a[['rebuild','weight','plateau','ramp','new_point']].max().max()<.0002
 a=parts('newstate');assert a.points.sum()==35671 and a[['original','leakage','hidden_leak','shifted','shifted_hidden','flat_hidden','flat']].max().max()<.0002
 a=parts('timeline');assert set(a.sign)=={-1,1} and a.changed.sum()==8640 and a.sampled.sum()==270 and a.plateau.max()<.0002
 a=read('sequential');assert len(a)==11 and a.confirmation_change.sum()==0 and a[['raw_error','protected_error','tracking_error']].max().max()<.000001
 a=read('admission').iloc[-1];assert (a.runs,a.points,a.supported,a.supported_points)==(30,16611,27,16279)
 b=read('performance').query("cohort=='late'").set_index('method')
 r=read('responses').query('hours==72 and amp==2').set_index('method')
 f=read('factor').query("rule=='own'").set_index(['history','response'])
 k=read('risk').query("phase=='ramp'").set_index(['method','endpoints'])
 for u,v in [(('strict','none'),'old_strict')]+[(('thermal',i),i) for i in ['odd','dridge','oddrandom','smallnet']]:
  for col in ('threshold','mae','increment','background'):same(f.loc[u,col],b.loc[v,col])
  for col in ('plateau','both','reverse'):same(f.loc[u,col],r.loc[v,col])
  if v!='oddrandom':
   same(f.loc[u,'clean6'],k.loc[(v,6),'quiet_new'])
   same(r.loc[v,'before'],k.loc[(v,1),'new_run'])
 for v in ('old_strict','rolling','odd','fixed','split','dridge','old_bounded','odd_only'):
  a=read('timelines').query("method==@v and rule=='long' and start_hour==72").iloc[0]
  same([a.hit,a.both,a.anyhit],[r.loc[v,t] for t in ('plateau','both','anyhit')])
  same(k.loc[(v,1),'new_run'],read('delays').query("method==@v and rule=='long'").h72.iloc[0])
 z=read('profile').merge(read('curves'),on=['method','hour'])
 assert len(z)==5*22
 for col in ('input','monitored','tracked'):same(z[col+'_x'],z[col+'_y'])
 same(read('contamination').query("method=='odd'")['mean'],[0,.5,1])
 print('PASS | 41 tables | 48 distinct fits | 11 sequential comparisons | calibration, factor, timeline and plotted samples consistent')
if __name__=='__main__':main()

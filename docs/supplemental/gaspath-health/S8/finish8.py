from common5 import *
D=Path('reports/s8_codex'); R=Path('runs/s8_codex')
assert len(list(R.glob('*.npz')))==56
assert len(list(R.glob('*.pt')))==54
assert len(pd.read_csv(D/'mae.csv'))==176
assert len(pd.read_csv(D/'paired.csv'))==448
rows=[]
for k in ('lag','multiscale','ridge','raw','pre_branch','rand_branch','pre_shared'):
 assert (R/f'{k}_replay.ok').exists()
 a=pd.read_csv(D/f'slow_{k}.csv')
 b=pd.read_csv(D/f'bg_{k}.csv')
 assert len(b)==2 and b.iloc[0].per100h<=3.000001
 assert len(a)==204 and not a.duplicated(['hours','probe','amp','horizon']).any()
 assert a.trials.equals(a.hours.map({1:2946,6:1109,24:334}).rename('trials'))
 assert (a.disturbed-a.background==a.added-a.removed).all()
 assert (a.correct<=a.added).all() and (a.added<=a.trials-a.background).all()
 assert a.run_rate.between(0,1).all()
 for (h,phase,local,amp),t in a.groupby(['hours','horizon',a.probe>0,a.amp.abs()]):
  assert len(t)==(16 if local else 2)
  rows.append([k,h,phase,'local' if local else 'common',amp,t.trials.iloc[0],t.runs.iloc[0],t.run_rate.mean(),(t.correct/t.trials).mean(),((t.added-t.removed)/t.trials).mean(),b.iloc[1].per100h])
pd.DataFrame(rows,columns='model hours horizon type abs_deg trials runs seg_equal_correct trial_equal_correct net_event_rate bg100h'.split()).to_csv(D/'overview.csv',index=False,float_format='%.8f')
print('verified 56 predictions, 54 checkpoints, 7 replays')

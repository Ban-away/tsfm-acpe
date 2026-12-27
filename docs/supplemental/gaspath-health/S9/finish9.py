from three_play import *
import importlib
rows=[];details=[];summary=[]
for stem,mod in [('play','play9'),('bal','balanced9'),('geo','joint9'),('trio','three_play'),('peer','peer9'),('shift','shift9'),('trend','trend9'),('gate','gate9')]:
 o=importlib.import_module(mod)
 assert len(set(o.methods))==len(o.methods)
 assert set(D.glob(stem+'_*.csv'))=={D/f'{stem}_{k}_{v}.csv' for k,v in o.methods}
 lengths={h:len(o.trials(h)) for h in [1,6,24]}
 for k,v in o.methods:
  a=pd.read_csv(D/f'{stem}_{k}_{v}.csv')
  assert len(a)==204 and not a.duplicated(['hours','probe','amp','horizon']).any()
  assert (a.trials==a.hours.map(lengths)).all()
  assert (a.cal100<= (1.5 if v in ['strict','geoLow','trendLow'] else 3.)).all()
  assert (a.disturbed-a.background==a.added-a.removed).all() and (a.correct<=a.added).all()
  assert (a.added<=a.trials-a.background).all() and a.run_rate.between(0,1).all()
  a['experiment']=stem
  a['cohort']=k.split('-')[0] if '-' in k else 'all'
  a['model']=k.split('-')[-1]
  details.append(a)
  for (h,phase,local,amp),t in a.groupby(['hours','horizon',a.probe>0,a.amp.abs()]):
   assert len(t)==(16 if local else 2)
   rows.append([stem,t.cohort.iloc[0],t.model.iloc[0],v,h,phase,'local' if local else 'common',amp,t.trials.iloc[0],t.runs.iloc[0],t.run_rate.mean(),(t.correct/t.trials).mean(),((t.added-t.removed)/t.trials).mean(),t.cal100.iloc[0],t.late100.iloc[0],t.run_rate.min(),t.run_rate.max(),t[t.amp>0].run_rate.mean(),t[t.amp<0].run_rate.mean()])
 summary.append([stem,len(o.methods),*lengths.values()])
a=pd.concat(details,ignore_index=True)
a.to_csv(D/'replays.csv',index=False,float_format='%.9f')
p=pd.DataFrame(rows,columns='experiment cohort model mode hours horizon type abs_deg trials runs seg_equal_correct trial_equal_correct net_event_rate cal100h bg100h min_condition max_condition positive negative'.split())
p.to_csv(D/'overview.csv',index=False,float_format='%.8f')
print(summary,len(a))
print(p.query("cohort=='all' and hours==24 and horizon=='end' and model=='pre' and experiment in ['trio','peer','trend','shift']").pivot(index=['experiment','mode','bg100h'],columns=['type','abs_deg'],values='seg_equal_correct').round(4))

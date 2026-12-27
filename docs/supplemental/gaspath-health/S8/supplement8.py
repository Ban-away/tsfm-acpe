from review8 import *
rows=[]
est={}
for name in ['pre_last','rand_last','pre_branch','raw','ridge']:
 items=[]
 for sd in ([0] if name=='ridge' else [42,123,789]):
  z=np.load(R/f'few_{name}_{sd}.npz')
  assert np.array_equal(z['idx'],seq)
  items.append(abs(z['pred'][:,0]-vec[seq,0]))
 est[name]=np.mean(items,0)
for label,mask in [('cal',cal),('late',te)]:
 for k in ['rand_last','pre_branch','raw','ridge']:
  delta=by((est['pre_last']-est[k])[mask[seq]],s[mask])
  rows.append([label,k,len(delta),np.mean(delta),*ci(delta),np.median(delta),(delta<0).sum(),np.min(delta),np.max(delta)])
z=pd.DataFrame(rows,columns='period contrast runs diff lo hi median wins min max'.split())
z.to_csv(D/'few_temp.csv',index=False,float_format='%.8f')
print(z.round(4).to_string(index=False))
rows=[]
for method in ['spatial','strict']:
 for k in ['multiscale','raw','pre_branch','rand_branch']:
  a=pd.read_csv(D/f'{method}_{k}.csv')
  assert len(a)==(204 if method=='spatial' else 68)
  assert (a.cal100<= (3 if method=='spatial' else 1.5)).all()
  assert (a.correct<=a.added).all() and (a.added<=a.trials-a.background).all()
  assert (a.disturbed-a.background==a.added-a.removed).all()
  for (h,phase,local,amp),t in a.groupby(['hours','horizon',a.probe>0,a.amp.abs()]):
   assert len(t)==(16 if local else 2)
   rows.append([method,k,h,phase,'local' if local else 'common',amp,t.trials.iloc[0],t.runs.iloc[0],t.run_rate.mean(),(t.correct/t.trials).mean(),((t.added-t.removed)/t.trials).mean(),t.cal100.iloc[0],t.late100.iloc[0],t.run_rate.min(),t.run_rate.max()])
v=pd.DataFrame(rows,columns='method model hours horizon type abs_deg trials runs seg_equal_correct trial_equal_correct net_event_rate cal100h bg100h min_condition max_condition'.split())
v.to_csv(D/'spatial_overview.csv',index=False,float_format='%.8f')
print(v.query('hours==24 and horizon=="end" and abs_deg==4').round(5).to_string(index=False))

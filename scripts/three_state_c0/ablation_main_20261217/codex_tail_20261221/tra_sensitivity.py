import numpy as np,glob,os,pandas as pd
from pathlib import Path
P=Path(__file__).resolve().parent
os.chdir(P)
q=dict(np.load('tra_dist.npz'));a=[]
for p in (50,75,90,95):
 r=np.percentile(q['tr'][:,2],p);m=q['te'][:,2]>r;y=q['y']==0
 for seed in [42,456,789,2024]:
  b=dict(np.load(glob.glob('../T21_non*/raw_scores/nc_DS02_full_s%d.npz'%seed)[0]))
  assert np.array_equal(b['y'],q['y']) and np.array_equal(b['units'],q['units']) and np.array_equal(b['wt'],q['te'][:,0])
  v=b['scores']>np.percentile(b['val_scores'].astype(float),99)
  a.append([p,seed,r,(m&y).sum(),(v&m&y).sum(),(v&~m&y).sum(),v[m&y].mean(),v[~m&y].mean()])
d=pd.DataFrame(a,columns='q seed angle n high low ph pl'.split());d.to_csv('audit_range_sensitivity.csv',index=False)
v=d.groupby('q').mean();v['portion']=v.high/(v.high+v.low);print(v.round(5).to_string())

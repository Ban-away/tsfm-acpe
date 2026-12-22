import os,glob,numpy as np,json,h5py,csv
from sklearn.metrics import average_precision_score,roc_auc_score
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
def calc(s,y,yl,t):
 assert np.isfinite(s).all()
 p=s>t; y=y==1; tp=(p&y).sum();fp=(p&~y).sum();fpr=fp/(~y).sum()
 return [np.mean([tp/max(1,p.sum()),2*tp/(p.sum()+y.sum()),1-fpr,average_precision_score(y,s),roc_auc_score(yl,s)]),fpr]
def ref(ds,seed):
 return np.load(glob.glob('T21_non*/raw_scores/nc_'+ds+'_full_s'+str(seed)+'.npz')[0])
from pathlib import Path
datasets='DS01 DS03 DS04 DS05 DS06 DS07 DS08a DS08c HPT HPTLPT LPCHPC HPC ALL'.split()
rows=[]
for d in datasets:
 f=Path(glob.glob('T21_non*/per_seed/nc_'+d+'_full_s42.json')[0] if d.startswith('DS') else 'T19_unit_holdout/per_seed/t19_'+d+'_full_s42.json')
 j=json.loads(f.read_bytes());refsha=j['strict_stats']['stats_sha256']
 z=dict(np.load(f.parent.parent/'raw_scores'/(f.stem+'.npz')))
 for seed in [42,123,456,789,2024]:
  t=f't34_cnnae_{d}_s{seed}'
  p=Path('T34_cnnae/per_seed/'+t+'.json')
  if not p.exists():continue
  try:
   u=json.loads(p.read_bytes());b=dict(np.load('T34_cnnae/raw_scores/'+t+'.npz'))
   assert u['strict_stats']['stats_sha256']==refsha,'stats'
   for k in ['units','wt','y','yl']:assert np.array_equal(b[k],z[k]),k
   assert np.allclose(b['scores_ch'].max(axis=1),b['scores']),'scores'
   assert np.isfinite(b['val_scores']).all() and len(b['val_scores'])==len(z['val_scores']),'val'
   th=np.percentile(b['val_scores'].astype(float),99)
   score,fpr=calc(b['scores'],b['y'],b['yl'],th)
   assert abs(score-u['composite5'])<1e-6,(score,u['composite5'])
   assert Path('T34_cnnae/checkpoints/'+t+'.pt').stat().st_size>10000
   rows.append([d,seed,score,fpr,th])
  except Exception as e:print(t,str(e)[:86])
print('verified',len(rows))
with open('codex_tail_20261221/audit_T34.csv','w',newline='') as h:
 w=csv.writer(h); w.writerow('dataset seed score fpr p99'.split());w.writerows(rows)

import numpy as np,glob,os,json,csv
from pathlib import Path
from sklearn.metrics import roc_auc_score,average_precision_score
os.chdir(Path(__file__).resolve().parents[1])
out=[]
for d in 'HPT HPTLPT LPCHPC HPC ALL'.split():
 data=[]
 for i in [42,123,456,789,2024]:
  a=glob.glob(f'T19_*/raw_scores/*{d}_full_s{i}.npz')
  a=[p for p in a if ('unit_holdout' in p if i==42 else 'multiseed' in p) and '_'+d+'_' in p]
  c=f'T34_cnnae/raw_scores/t34_cnnae_{d}_s{i}.npz'
  if not a or not os.path.exists(c):continue
  row=[]
  for p in [a[0],c]:
   b=dict(np.load(p));s=b['scores'];y=b['y'].astype(bool);l=b['yl'].astype(bool);pr=s>np.percentile(b['val_scores'].astype(float),99)
   row.extend([roc_auc_score(y,s),roc_auc_score(y[~l],s[~l]),pr[~y].mean(),pr[y].mean(),average_precision_score(y,s),roc_auc_score(l,s)])
  data.append(row);out.append([d,i]+row)
 if data:print(d,len(data),' '.join('%.4f'%v for v in np.mean(data,0)))

with open('codex_tail_20261221/agtf_comparison.csv','w',newline='') as h:
 w=csv.writer(h); w.writerow(['dataset','seed']+[m+'_'+k for m in ['full','cnn'] for k in ['auc','early','fpr','recall','ap','late']]);w.writerows(out)
print('recall gap',np.mean([r[11]-r[5] for r in out if r[0]=='HPTLPT']))

import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import numpy as np,pandas as pd,glob,json
from sklearn.metrics import roc_auc_score,average_precision_score
P=Path(__file__).resolve().parent
os.chdir(P.parent)
def met(s,v,y,l):
 y=y.astype(bool);l=l.astype(bool);e=y&~l;t=np.percentile(v.astype(float),99);p=s>t;tp=(p&y).sum()
 fpr=p[~y].mean();pr=tp/max(1,p.sum());rec=p[y].mean();f1=2*tp/(p.sum()+y.sum())
 auc=roc_auc_score(y,s);aucl=roc_auc_score(l,s);ap=average_precision_score(y,s)
 r=dict(n=len(y),healthy=(~y).sum(),auc=auc,aucl=aucl,ap=ap,precision=pr,fpr=fpr,rec=rec,early=p[e].mean(),late=p[l].mean(),thr=t,score=np.mean([fpr*-1+1,pr,f1,ap,aucl]))
 for q in (1,3,5):
  h=np.sort(s[~y]);cut=h[-1-int(len(h)*q/100)]
  r[f'e{q}']=(s[e]>cut).mean();r[f'l{q}']=(s[l]>cut).mean()
 return r
rows=[]
for f in glob.glob('T17_loo/supplement_eval/*leaveout.npz'):
 j=json.load(open(f.replace('_leaveout.npz','_supp.json'),encoding='utf8'));z=dict(np.load(f));t=j['tag']
 b=dict(np.load('T17_loo/raw_scores/'+t+'.npz'))
 for name,d,s in [('fixed',b,b['scores']),('held',z,z['scores_max'])]:
  r=met(s,b['val_scores'],d['y'],d['yl'])
  assert abs(r['thr']-j['threshold_p99_orig'])<1e-6
  if name=='held':assert abs(r['score']-j['leaveout_eval']['composite5'])<1e-5
  rows.append(dict(group=name,unit=j['leaveout_unit'],seed=t.split('_s')[-1],**r))
a=pd.DataFrame(rows);a.to_csv(P/'audit_loo.csv',index=False)
print(a.groupby(['group','unit'])[['n','healthy','auc','score','fpr','rec','early','late']].mean().round(4).to_string(),flush=True)
rows=[]; channel=[];units=[]
for d in 'DS01 DS02 DS03 DS04 DS05 DS06 DS07 DS08a DS08c HPT HPC HPTLPT LPCHPC ALL'.split():
 for i in [42,123,456,789,2024]:
  if d.startswith('DS'):f=glob.glob(f'T21_non*/raw_scores/nc_{d}_full_s{i}.npz')
  else:f=glob.glob(('T19_unit_holdout' if i==42 else 'T19_multiseed')+f'/raw_scores/t19_{d}_full_s{i}.npz')
  if not f:continue
  c=glob.glob(f'T34_cnnae/raw_scores/t34_cnnae_{d}_s{i}.npz') if d!='DS02' else glob.glob(f'T21_non*/raw_scores/nc_DS02_cnnae_s{i}.npz')
  for method,path in [('full',f[0]),('cnn',c[0])]:
   z=dict(np.load(path))
   r=met(z['scores'],z['val_scores'],z['y'],z['yl'])
   rows.append(dict(ds=d,seed=i,model=method,**r))
   if method=='full':
    for u in np.unique(z['units']):
     m=z['units']==u;y=z['y'][m].astype(bool);pred=z['scores'][m]>r['thr']
     units.append(dict(ds=d,seed=i,unit=u,n=sum(m),health=sum(~y),fpr=pred[~y].mean(),rec=pred[y].mean()))
    if d.startswith('DS') or i==42:continue
    for rule in ['max','top3','all']:
     def val(raw):
      return raw.max(1) if rule=='max' else np.sort(raw,axis=1)[:,-3:].mean(1) if rule=='top3' else raw.mean(1)
     s=val(z['channel_residual']);v=val(z['val_channel'])
     assert np.allclose(s,z['scores' if rule=='max' else 'test_'+rule]) and np.allclose(v,z['val_scores' if rule=='max' else 'val_'+rule])
     a=met(z['scores' if rule=='max' else 'test_'+rule],z['val_scores' if rule=='max' else 'val_'+rule],z['y'],z['yl'])
     channel.append(dict(ds=d,seed=i,rule=rule,**a))
for name,r in [('cross',rows),('channel',channel),('units',units)]:
 pd.DataFrame(r).to_csv(P/('audit_'+name+'.csv'),index=False)
 print(name,len(r),flush=True)

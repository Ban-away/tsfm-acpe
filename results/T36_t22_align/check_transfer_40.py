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
out=[]
for d in 'DS01 DS03 DS04 DS05 DS06 DS07 DS08a DS08c'.split():
 with h5py.File(glob.glob('D:/Development/paper/data/main/N-CMAPSS/data_set/N-CMAPSS_'+d+'*.h5')[0]) as h:a=h['A_dev'][:]
 for seed in [42,123,456,789,2024]:
  t=f't22_s{seed}_{d}'
  b=dict(np.load('T22_transfer/raw_scores/'+t+'.npz')); j=json.load(open('T22_transfer/per_seed/'+t+'.json',encoding='utf8'))
  if seed==42:
   mask=np.zeros(len(b['cal_wt']),bool)
   for u in j['dev_ids']:
    x=a[a[:,0]==u];m=b['cal_units']==u;ix=b['cal_wt'][m].astype(int)
    mask[m]=(x[ix-59,1]==x[ix,1])&(x[ix,1]==x[ix+1,1])
    assert np.all(x[ix,3]==1)
   keys=[b['cal_units'],b['cal_wt']]
  assert all(np.array_equal(k,b[n]) for k,n in zip(keys,['cal_units','cal_wt']))
  c=dict(ref(d,42))
  def key(z):return z['units'].astype(np.int64)*100000000+z['wt']
  ix=np.argsort(key(b));i=ix[np.searchsorted(key(b)[ix],key(c))]
  assert all(np.array_equal(b[k][i],c[k]) for k in ['units','wt','y','yl'])
  val=np.percentile(b['cal_scores'][mask].astype(float),99)
  z=[d,seed,len(i),mask.sum(),val]
  for th in [j['source_p99'],val]:z+=calc(b['scores'][i],c['y'],c['yl'],th)
  f=glob.glob(f'T21_non*/raw_scores/nc_{d}_full_s{seed}.npz')
  if f:
   r=dict(np.load(f[0]));assert all(np.array_equal(r[k],c[k]) for k in ['units','wt','y','yl'])
   z+=calc(r['scores'],r['y'],r['yl'],np.percentile(r['val_scores'].astype(float),99))
  else:z+=[np.nan,np.nan]
  out.append(z)
 print(d,np.round(np.nanmean(np.array([r[5:] for r in out[-5:] if np.isfinite(r[-1])]),0),4))
with open('codex_tail_20261221/audit_T36_matched.csv','w',newline='') as h:
 w=csv.writer(h); w.writerow('dataset seed test ncal p99 frozen fpr1 recal fpr2 retrained fpr3'.split());w.writerows(out)


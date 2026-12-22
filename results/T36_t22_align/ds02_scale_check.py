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

z=dict(np.load('P1A_strict/raw_scores/p1a_full_s42.npz'))
tr=[];va=[];te={}
with h5py.File('D:/Development/paper/data/main/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5') as h:
 for part in ('dev','test'):
  a=h['A_'+part][:]
  for u in np.unique(a[:,0]).astype(int):
   ids=np.flatnonzero(a[:,0]==u);assert ids[-1]-ids[0]+1==len(ids)
   x=h['X_s_'+part][ids[0]:ids[-1]+1].astype(np.float32)
   w=h['W_'+part][ids[0]:ids[-1]+1,:4].astype(np.float32)
   if u in [2,5,10,16,18]:
    t=np.arange(59,len(ids)-2,60);t=t[a[ids[t+1],1]<3]
    assert np.all(a[ids[t[:,None]+np.arange(-59,2)],3]==1)
    pairs=[(x[j-59:j+1],w[j-59:j+1]) for j in t];va.extend(pairs[:len(t)//5]);tr.extend(pairs[len(t)//5:])
   else:
    t=z['wt'][z['units']==u].astype(int)
    te[u]=(x,w,t)
assert (len(tr),len(va))==(1715,427)
xr,wr=map(np.concatenate,zip(*tr))
mx=xr.mean(0,dtype=float);sx=xr.std(0,dtype=float)+1e-6
med=np.median(xr,0);mad=np.median(abs(xr-med),0)*1.4826+1e-6
coef=np.linalg.lstsq(np.c_[wr,np.ones(len(wr))],xr,rcond=None)[0]
def score(x,w):
 raw=x.reshape(-1,60,14);n=(raw-mx)/sx
 pred=(np.c_[w.reshape(-1,4),np.ones(x.size//14)]@coef).reshape(-1,60,14)
 assert np.allclose(n-(pred-mx)/sx,(raw-pred)/sx)
 return np.stack([((n-pred)**2).mean(1).max(1),(((raw-pred)/sx)**2).mean(1).max(1),(abs(n.mean(1)-med)/mad).max(1),(abs(raw.astype(float).mean(1)-med)/mad).max(1)])
vs=score(*map(np.concatenate,zip(*va)))
ss=np.empty((4,len(z['wt'])))
for u,(x,w,t) in te.items():
 ix=np.where(z['units']==u)[0]
 for i in range(0,len(ix),512):
  r=t[i:i+512,None]+np.arange(-59,1);ss[:,ix[i:i+512]]=score(x[r],w[r])
summary={}
for k,m in enumerate(['ols','mad']):
 old=dict(np.load('P1A_strict/raw_scores/p1a_'+m+'.npz'))
 for name in ['units','wt','y','yl']:assert np.array_equal(old[name],z[name])
 assert np.allclose(ss[2*k],old['scores']) and np.allclose(vs[2*k],old['val_scores']),m
 s=ss[2*k+1];v=vs[2*k+1];th=np.percentile(v,99)
 summary[m]=dict(composite_fpr=calc(s,z['y'],z['yl'],th),p99=th,auc=roc_auc_score(z['y'],s))
 np.savez('codex_tail_20261221/p1a_corrected_'+m+'.npz',scores=s,val_scores=v,**{x:z[x] for x in ('wt','units','y','yl')})
print(summary)
Path('codex_tail_20261221/p1a_corrected.json').write_text(json.dumps(summary,indent=2))


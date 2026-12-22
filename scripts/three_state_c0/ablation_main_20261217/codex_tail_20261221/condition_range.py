from pathlib import Path
import numpy as np,pandas as pd,h5py,glob,os
P=Path(__file__).resolve().parent
os.chdir(P.parent)
tr=[];va=[];te={}
z=dict(np.load(glob.glob('T21_non*/raw_scores/nc_DS02_full_s42.npz')[0]))
with h5py.File(glob.glob('D:/Development/paper/data/main/N-CMAPSS/data_set/N-CMAPSS_DS02*')[0]) as h:
 for part in ('dev','test'):
  a=h['A_'+part][:]
  for u in np.unique(a[:,0]).astype(int):
   ix=np.where(a[:,0]==u)[0]; w=h['W_'+part][ix[0]:ix[-1]+1,:4].astype(float);cyc=a[ix,1]
   ts=np.arange(59,len(w)-2,60)
   def feat(ts):
    t=ts[(cyc[ts-59]==cyc[ts])&(cyc[ts]==cyc[ts+1])]
    tra=w[t[:,None]+np.arange(-59,1),2]
    return np.c_[t,tra.mean(1),np.ptp(tra,axis=1),np.abs(np.diff(tra,axis=1)).sum(1)]
   if u in [2,5,10,16,18]:
    ts=ts[cyc[ts+1]<3];nv=len(ts)//5;tr.extend(feat(ts[nv:]));va.extend(feat(ts[:nv]))
   else:
    te[u]=feat(ts[ts>=60]);assert np.array_equal(te[u][:,0],z['wt'][z['units']==u])
tr=np.array(tr);va=np.array(va);te=np.vstack([te[k] for k in sorted(te)])
assert len(tr)==1710 and len(va)==427 and len(te)==33428
print('quartiles',np.percentile(tr[:,2],[25,50,75,90]))
r=np.percentile(tr[:,2],75)
out=[]
for file in glob.glob('T21_non*/raw_scores/nc_DS02_full_s*.npz')+glob.glob('T21_non*/raw_scores/nc_DS02_no_s*.npz'):
 b=dict(np.load(file));assert all(np.array_equal(z[k],b[k]) for k in ('units','wt','y','yl'))
 tag=Path(file).stem; th=np.percentile(b['val_scores'].astype(float),99)
 for unit in [0,11,14,15,20]:
  for stage,mask in [('H',z['y']==0),('E',(z['y']==1)&(z['yl']==0)),('L',z['yl']==1)]:
   for g in [0,1]:
    m=mask&((te[:,2]>r)==g)&((z['units']==unit)|(unit==0))
    if m.sum()==0:continue
    scores=b['scores'][m]/th
    out.append(dict(model=tag.split('_')[2],seed=tag.split('_s')[-1],unit=unit,stage=stage,g=g,n=m.sum(),rate=(scores>1).mean(),median=np.median(scores),p95=np.percentile(scores,95)))
a=pd.DataFrame(out);a.to_csv(P/'audit_tra.csv',index=False)
v=a[(a.seed!='123')&(a.unit==0)]
print(v.groupby(['model','stage','g'])[['n','rate','median','p95']].mean().round(4))
print(a[(a.seed!='123')&(a.unit>0)&(a.stage=='H')].groupby(['unit','g','model'])[['rate','n']].mean().round(4))
print('high',r,(tr[:,2]>r).sum(),(va[:,2]>r).sum(),(te[:,2]>r).sum())
np.savez(P/'tra_dist.npz',tr=tr,va=va,te=te,units=z['units'],y=z['y'],yl=z['yl'])

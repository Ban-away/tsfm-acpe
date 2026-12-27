from pathlib import Path
import numpy as np,pandas as pd,sys,os,hashlib,fcntl
D=Path('reports/s10_codex');R=Path('runs/s10_codex')
v3=Path('runs/sec_v3');v4=Path('runs/sec_v4')
raw=np.concatenate([np.load(v4/'early.npy'),np.load(v3/'signals.npz')['v'],np.load(v3/'test.npz')['v']])
tb=pd.concat([pd.read_csv(i) for i in [v4/'early.csv',v3/'steps.csv',v3/'confirm.csv']],ignore_index=True)
assert len(tb)==len(raw)==721 and tb.time.is_unique
tb.time=pd.to_datetime(tb.time)
assert tb.groupby('seg').time.apply(lambda x:x.max().year-x.min().year).max()==0
gap=abs(raw[:,248:256,0]-raw[:,248:256,1]).mean(1)
good=(tb.history>=64)&(gap<=100)
def meanby(a,b):
 return np.stack([a[b==i].mean(0) for i in np.unique(b)])
def view(h):
 ids=tb[good&(tb.limit>h)].sort_values('time').index.to_numpy()
 b=tb.loc[ids];x=raw[ids,192:257+h]
 assert np.isfinite(x).all()
 t=b.time.values;seg=b.seg.values;yr=b.time.dt.year.values
 masks=[yr<2023,yr==2023,yr>=2024]
 for j,k in zip(masks,masks[1:]):
  assert not set(seg[j])&set(seg[k]) and t[j].max()+np.timedelta64(64+h,'s')<t[k].min()
 assert np.allclose(x[:,:,9],x[:,:,-8:].mean(2))
 assert np.allclose(x[:,67,0]-x[:,63,0],b.step.values)
 X=x[:,:,[0,1,6,7]]
 Y=np.stack([x[:,:,4]/np.sqrt((x[:,:,6]+273.15)/288.15),x[:,:,5]*1000,x[:,:,9],x[:,:,10]],2)
 Y=Y[:,64:]-Y[:,56:64].mean(1,keepdims=True)
 return ids,X,Y,seg,masks
def lock(name):
 z=(R/(name+'.lock')).open('a');fcntl.flock(z,fcntl.LOCK_EX|fcntl.LOCK_NB);return z
def atomic(f,**v):
 tmp=f.with_suffix('.partial.npz');np.savez(tmp,**v);tmp.replace(f)
if __name__=='__main__':
 rows=[];phase=[]
 for h in [32,96]:
  ids,X,Y,seg,masks=view(h)
  step=tb.step.values[ids]
  for fold,m in zip(['fit','cal','late'],masks):
   t=tb.time.values[ids[m]]
   rows.append([h,fold,m.sum(),len(set(seg[m])),sum(step[m]>0),sum(np.diff(t)<=np.timedelta64(64+h,'s')),(abs(X[m,-5:,0]-X[m,-5:,1]).mean(1)<=100).mean()])
   for direct,flag in [('all',m),('up',m&(step>0)),('down',m&(step<0))]:
    if not flag.any():continue
    z=Y[flag]/step[flag,None,None]*200
    a=np.stack([np.median(z[seg[flag]==i],0) for i in np.unique(seg[flag])])
    end=np.median(a[:,-5:],1)
    times=np.argmax(a>=end[:,None]*.5,axis=1)
    ok=(end[:,:3]>0).all(1)
    dt=times[ok,2]-times[ok,0]
    phase.append([h,fold,direct,len(a),ok.sum(),*np.median(times[ok,:3],0),np.median(dt),sum(dt>0),*np.median(end[:,:3],0)])
 for data,name,cols in [(rows,'support','seconds period events runs up adjacent_overlap terminal_within100'),(phase,'phase','seconds period direction runs concordant speed_half pressure_half mean_half paired_delay later end_speed end_pressure end_temp')]:
  z=pd.DataFrame(data,columns=cols.split());print(z.round(3).to_string(index=False));z.to_csv(D/(name+'.csv'),index=False,float_format='%.7f')
 print('rejections',sum(gap>100),sum(tb.history<64),sum(~good))

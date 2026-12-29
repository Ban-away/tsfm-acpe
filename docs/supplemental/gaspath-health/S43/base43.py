"""S43. Only aggregate tables leave the controlled workspace."""
from pathlib import Path
import numpy as np,pandas as pd,fcntl,sys,hashlib,os
from base42 import data as old, R as OLD,mean
D=Path('reports/s43_codex');R=Path('runs/s43_codex')
def guard(name):
 f=(R/(name+'.lock')).open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return f
def save(name,**kw):
 t=R/('.'+name+'.npz');np.savez(t,**kw);t.replace(R/(name+'.npz'))
def table(key,rows,cols):
 d=pd.DataFrame(rows,columns=cols.split())
 assert len(d) and np.isfinite(d.select_dtypes('number')).all().all(),key
 f=D/(key+'.tmp');d.to_csv(f,index=False,float_format='%.11g');f.replace(D/(key+'.csv'))
def data():
 with np.load(R/'sample.npz') as f:return dict(f)
def build():
 from matched37 import minute
 lock=guard('sample')
 if (R/'sample.npz').exists():return
 m,X=minute();ts=m.index.values.astype('datetime64[s]').astype(int)
 o=old();ends=np.load('runs/s26_codex/aligned.npz')['end'];source=np.load('runs/s38_codex/sample.npz')
 ranks,starts=np.unique(source['g'],return_index=True)
 lengths=m[m.usable].groupby('segment').size()
 ext=lengths.index[(~lengths.index.isin(ranks))&(lengths.index>ranks[44])&(lengths>=900)]
 assert len(ext)==3 and len(ranks)==75
 t=(X(90)+X(94))/2;raw=np.c_[X(155),t,X(66),sum(X(k) for k in [220,221,222,223,224,227,228,229])/8,X(262)/np.sqrt((t+273.15)/288.15),1000*X(60),X(6)]
 selected=(m.usable.values & np.isin(m.segment.values,ranks[:28]))
 power=raw[selected,0];cmd=raw[selected,-1]
 table('command',[[len(power),*np.quantile(abs(power-cmd),[.25,.5,.95]),(abs(cmd)<1).sum(),(abs(cmd-power)>1000).sum()]],'minutes q25 q50 q95 near_zero gap_over_1000')
 records=[];phase=[];delays=[];boundary=[]
 keep=m[m.usable].groupby('segment').head(1);start=dict(zip(keep.segment,m.index.get_indexer(keep.index)))
 for j,seg in enumerate([*ranks,*ext]):
  beg=start[seg]
  if j<75:
   q=np.flatnonzero(source['g']==seg)
   a=np.searchsorted(ts,ends[q[0]]-1800)
   b=a+30*len(q)
   assert 59<=a-beg<=63
   assert np.array_equal(ts[a+29:b:30]+60,ends[q])
   period=int(source['p'][q[0]])
  else:
   a=beg+60;b=a+(lengths.loc[seg]-60)//30*30;period=3
  assert b<=beg+lengths.loc[seg] and m.usable.values[a:b].all() and np.all(m.segment.values[a:b]==seg)
  assert np.all(np.diff(ts[a:b])==60) and np.isfinite(raw[a:b]).all()
  delays.append(a-beg);phase.append(period);boundary.append([a,b])
  r=raw[a:b,:6].reshape(-1,10,6).mean(1);U=r[:,:3]
  z=U/[1000,10,1]-[5,2.5,100]
  design=np.column_stack([z]+[z[:,j1]*z[:,k1] for j1 in range(3) for k1 in range(j1,3)])
  C=r[:,3:]-design@o['coef'];dev=C-C[:36].mean(0)
  pos=np.arange(15,len(C)//3-12)
  assert len(pos)>0
  h=(pos[:,None]+1)*3+np.arange(-48,0);f=(pos[:,None]+1)*3+np.arange(36)
  u=U[h];x=dev[h];y=dev[f].reshape(-1,6,6,3).mean(2)[:,[0,2,5]]
  move=np.ptp(raw[a:b,0].reshape(-1,30),1)[pos]>=50
  assert h.max()<len(C)-35 and h.min()==0 and (h[:,-1]<f[:,0]).all()
  if j<75:
   qq=o['g']==j
   assert np.array_equal(o['pos'][qq],pos) and np.array_equal(o['move'][qq],move)
   assert abs(x-o['x'][qq]).max()<1.e-9 and abs(y-o['y'][qq]).max()<1.e-9
  records.append(dict(x=x,y=y,u=u,pos=pos,g=np.full(len(pos),j),p=np.full(len(pos),period),move=move))
 a,b=np.array(boundary).T;assert np.all(a[np.argsort(a)][1:]>=b[np.argsort(a)][:-1])
 assert max(b[28:45])<=min(a[45:]) and max(b[:28])<=min(a[28:45])
 d={k:np.concatenate([v[k] for v in records]) for k in records[0]}
 n=len(o['x']);d['case']=np.r_[o['case'],np.zeros(len(d['g'])-n,bool)]
 d['x'][:n]=o['x'];d['y'][:n]=o['y']
 rows=[]
 for i in range(4):
  q=d['p']==i;u=np.array(delays)[np.array(phase)==i]
  rows.append([i,len(u),q.sum(),u.min(),u.max(),sum(q&d['move']),sum(q&(d['pos']%28==15))])
 table('sample',rows,'phase groups points min_warmup max_warmup moving disjoint')
 print(rows)
 save('sample',**d)
def contrasts(x,u):
 # Differences to the 30 minute reference; no feature uses data beyond the cutoff.
 values=np.concatenate([x,u],2);a=values[:,-3:].mean(1)
 return np.stack([values[:,-k:].mean(1)-a for k in [1,6,12,24,48]],1)
def scales(v,tr):
 # Fitted with training windows only. Avoid infinities on tied inputs.
 return np.maximum(np.quantile(abs(v[tr]),.75,axis=0),1.e-7)
def features(d,tr):
 v=contrasts(d['x'],d['u'])
 return np.arcsinh(v/scales(v,tr))
def linear_fit(d,X,tr,cal,name):
 y=d['y'];x=d['x'];g=d['g'];a=x[:,-3:].mean(1)[:,None]
 w=1/np.bincount(g)[g[tr]]/len(np.unique(g[tr]))
 f=X.reshape(len(g),-1);f=(f-f[tr].mean(0))/f[tr].std(0).clip(1e-8)/np.sqrt(f.shape[1])
 H=np.c_[f,np.ones(len(f))];J=H[tr];b=(J.T*w)@(y-a)[tr].reshape(len(J),9);C=J.T*w@J
 scale=np.median(x[tr].std(1),0);best=np.inf
 for al in 10.**np.arange(-7,2):
  z=np.linalg.solve(C+np.diag([al]*(len(C)-1)+[0.]),b)
  err=abs((H[cal]@z).reshape(-1,3,3)+a[cal]-y[cal])
  loss=float(mean(err/scale,g[cal]).mean())
  if loss<best:best=loss;coef=z;alpha=al
 return (H@coef).reshape(-1,3,3)+a,[name,alpha,best]
def probe():
 d=data();g=d['g'];p=d['p'];x=d['x'];u=d['u'];y=d['y']
 # For the pilot only, use the first 28 segments, with a chronological 16/5/7 split.
 rows=[];fits=[]
 for stage in ['pilot','main']:
  tr=(g<16) if stage=='pilot' else (p==0)
  ca=((g>=16)&(g<21)) if stage=='pilot' else (p==1)
  val=((g>=21)&(g<28)) if stage=='pilot' else ca
  # Pilot uses already corrected deviation sequences. The S42 correction includes all 28 fitting segments.
  v=features(d,tr);a=x[:,-3:].mean(1)[:,None];f=dict(ridge=x-a,lag_x=v[:,:,:3],lag_u=v[:,:,3:],lag_all=v,history=np.concatenate([x-a,u-u[:,-3:].mean(1,keepdims=True)],2))
  ans={'recent':np.broadcast_to(a,y.shape)}
  for k,X in f.items():
   q,fit=linear_fit(d,X,tr,ca,k);ans[k]=q;fits.append([stage,*fit])
  for k,q in ans.items():
   for name,h in [('all',val),('moving',val&d['move'])]:
    z=mean(abs(q[h]-y[h]),g[h]);rows.append([stage,name,k,h.sum(),len(z),*z.mean((0,1)),*z.mean(0)[0]])
  if stage=='main':
   o=np.load(OLD/'ridge.npz')['ridge_diff'];assert abs(ans['ridge'][:len(o)]-o).max()<1e-6
   save('linear',**ans)
 table('linear_fit',fits,'stage method penalty objective')
 table('probe',rows,'stage subset method points groups T N P T1 N1 P1')
if __name__=='__main__':build();probe()

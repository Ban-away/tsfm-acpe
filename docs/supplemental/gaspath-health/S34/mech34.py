"""Additional information in shaft and pressure histories. Run in the protected project."""
from pathlib import Path
import numpy as np,pandas as pd,fcntl
from scipy.spatial.distance import pdist
from robust32 import solve,inputs
D=Path('reports/s34_codex'); R=Path('runs/s34_codex')
h=(R/'mech.lock').open('a');fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
def write(key,rows,labels):
 f=pd.DataFrame(rows,columns=labels.split())
 assert len(f) and not f.isna().any().any() and np.isfinite(f.select_dtypes('number')).all().all()
 path=D/(key+'.tmp');f.to_csv(path,index=False,float_format='%.10f');path.replace(D/(key+'.csv'))
def by(z,a):
 return np.stack([z[a==i].mean(0) for i in np.unique(a)])
def ci(z):
 draw=np.random.default_rng(4334).integers(len(z),size=(5000,len(z)))
 return np.quantile(z[draw].mean(1),[.025,.975])
S=Path('runs/s33_codex')
d=[np.load('runs/s32_codex/input.npz'),np.load('runs/s32_codex/secondary.npz'),np.load(S/'third.npz')]
x,y,g,dp=[np.concatenate([z[k] for z in d]) for k in ('x','y','g','dp')]
p=np.r_[d[0]['p'],np.full(len(d[1]['y']),3),np.full(len(d[2]['y']),4)]
a=np.load('runs/s26_codex/aligned.npz');w=a['w'];n=len(w)
assert np.array_equal(g[:n],a['g']) and np.array_equal(p[:n],a['f']) and np.all(np.diff(a['t'])>=160)
assert np.allclose(inputs(w)[1],y[:n]) and np.allclose(inputs(w)[0],x[:n],atol=1.e-5)
assert np.max(abs(w[:,:,9]-w[:,:,-8:].mean(2)))<1.e-7
s=w[:,:64,4]/np.sqrt((273.15+w[:,:64,6])/288.15)
assert np.allclose(x[:n,:64,1],s-s[:,-8:].mean(1,keepdims=True),atol=1e-5)
assert np.allclose(x[:n,:64,2],1000*(w[:,:64,5]-w[:,56:64,5].mean(1,keepdims=True)),atol=1e-5)
assert np.max(abs(x[:,64:,3]))==0 and np.allclose(x[:,-8:,0].mean(1),dp,atol=.0002)
assert [len(np.unique(g[p==k])) for k in range(5)]==[28,17,30,30,30]
assert not (set(g[p==0]) & set(g[p>0])) and not set(g[p==1]) & set(g[p>1])
hist=x[:,:56,1:3].astype(float).reshape(-1,7,8,2).mean(2)
M=np.column_stack([hist[:,:,0],hist[:,:,1]])
modes=dict(speed=slice(0,7),pressure=slice(7,14),joint=slice(0,14))
def fields(xx):
 q=xx[:,:,0].astype(float);z=[]
 for t in (4,8,16,32):
  u=q.copy();alpha=np.exp(-1/t)
  for j in range(1,160):u[:,j]=alpha*u[:,j-1]+(1-alpha)*q[:,j]
  z.append(.016*(u[:,-16:].mean(1)-u[:,56:64].mean(1)))
 return np.column_stack([q.reshape(-1,20,8).mean(2),xx[:,:64,3].astype(float).reshape(-1,8,8).mean(2),*z])
old=np.load(S/'design.npz')
B=fields(x);assert np.allclose(B[:len(old['B'])],old['B'],atol=1e-8)
U=np.vstack([old['u'],np.load(S/'thirdstate0.npz')['Y']])
ref=np.load(S/'replay.npz')
def weights(g):
 _,i,n=np.unique(g,return_inverse=True,return_counts=True)
 return 1/n[i]/len(n)
def project(X,ix):
 wt=weights(g[ix]);mu=wt@X[ix];sd=np.sqrt(wt@((X[ix]-mu)**2))
 Z=np.c_[np.ones(len(X)),(X-mu)/sd.clip(1e-6)]
 sw=np.sqrt(wt)[:,None]
 coef=np.linalg.lstsq(Z[ix]*sw,M[ix]*sw,rcond=1e-8)[0]
 res=M-Z@coef
 scale=np.sqrt(wt@(res[ix]**2)).clip(1e-6)
 return res/scale
def fit(z,u,ix,pen):
 wt=weights(g[ix]);A=z[ix];b=u[ix];ww=wt
 for _ in range(10):
  H=A.T*ww
  coef=np.linalg.solve(H@A+np.eye(A.shape[1])*A.shape[1]*pen,H@b)
  ww=wt*np.minimum(1,.15/np.maximum(abs(A@coef-b),1e-7))
 return coef
grid=10.**np.arange(-5,1)
ids=np.unique(g[p==0]);stats=[];cv=[];pred={}
for key,X in [('filter',B),('prior',np.c_[B,U])]:
 loss={k:[] for k in modes}
 for j in (14,21):
  tr=np.isin(g,ids[:j]);te=np.isin(g,ids[j:j+7])
  assert np.flatnonzero(tr).max()<np.flatnonzero(te).min() and np.max(p[tr|te])==0
  b=np.zeros_like(y);b[tr|te]=solve(X,y,g,dp,tr,tr|te,.0001,.15,1e6)
  V=project(X,tr)
  for tag,sl in modes.items():
   F=V[:,sl];v=np.column_stack([F[te]@fit(F,y-b,tr,t) for t in grid])
   loss[tag].append(by(abs((y-b)[te,None]-v),g[te]))
 base=ref[key];pred[key]=base
 V=project(X,p==0)
 for tag,sl in modes.items():
  F=V[:,sl]
  scores=np.vstack(loss[tag]).mean(0);best=np.argmin(scores)
  cv.extend([[key,tag,pen,score,int(i==best)] for i,(pen,score) in enumerate(zip(grid,scores))])
  q=F@fit(F,y-base,p==0,pen=grid[best]);pred[key+'_'+tag]=base+q
  if tag=='joint':
   shifted=q.copy()
   for phase in range(1,5):
    for group in np.unique(g[p==phase]):
     ix=np.flatnonzero((p==phase)&(g==group))
     shifted[ix]=np.roll(q[ix],len(ix)//2)
   pred[key+'_misaligned']=base+shifted
write('mech_grid',cv,'base channels penalty mae selected')
for phase in (1,2,3,4):
 for tag,sel in [('all',p==phase),('quiet',(p==phase)&(abs(dp)<60)),('moving',(p==phase)&(abs(dp)>=60)),('up',(p==phase)&(dp>=60)),('down',(p==phase)&(dp<=-60))]:
  if not sel.any():continue
  for label,b in pred.items():
   if '_' not in label:continue
   name,_=label.split('_');k=pred[name]
   v=by(np.column_stack([abs(y[sel]-k[sel]),abs(y[sel]-b[sel]),abs(b[sel]-k[sel])]),g[sel]);delta=v[:,1]-v[:,0]
   stats.append([phase,tag,label,int(sel.sum()),len(v),*v.mean(0),delta.mean(),*ci(delta),sum(delta<0)])
write('mech_effect',stats,'phase subset model samples groups base_mae mae correction delta low high wins')
print('regression complete',flush=True)
origin=w[:,56:64].mean(1)
power=x[:n,:,0].astype(float).reshape(-1,20,8).mean(2)
temp=x[:n,:64,3].astype(float).reshape(-1,8,8).mean(2)
labels=np.where(abs(dp)<60,0,np.sign(dp))
def pairs():
 blocks={(q,f):[] for q in ('power','thermal') for f in (.5,1,2)}
 for group in np.unique(g[p==2]):
  for layer in (-1,0,1):
   ix=np.flatnonzero((p==2)&(g==group)&(labels==layer))
   if len(ix)<2:continue
   a,b=np.triu_indices(len(ix),1)
   dif=np.stack([pdist(power[ix,:8])/np.sqrt(8)/30,pdist(power[ix,8:])/np.sqrt(12)/30,
                 pdist(origin[ix,1:2])/100,pdist(origin[ix,6:7])/2,pdist(origin[ix,7:8])/.5,
                 pdist(temp[ix])/np.sqrt(8)/.25],axis=1)
   for (q,f),pool in blocks.items():
    u=dif[:,:5] if q=='power' else dif
    pos=np.flatnonzero((u<=f).all(1))
    order=pos[np.argsort((u[pos]**2).sum(1),kind='stable')]
    seen=set()
    for i in order:
     if a[i] in seen or b[i] in seen:continue
     seen.update((a[i],b[i]));pool.append((ix[a[i]],ix[b[i]]))
 return blocks
rows=[];balance=[]
for (method,scale),pool in pairs().items():
 a,b=np.array(pool).T
 assert len(np.unique(np.r_[a,b]))==2*len(a) and np.array_equal(g[a],g[b])
 def rmse(x):return np.sqrt(((x[a]-x[b])**2).mean(1))
 v=np.column_stack([rmse(power[:,:8]),rmse(power[:,8:]),abs(origin[a,1]-origin[b,1]),abs(origin[a,6]-origin[b,6]),abs(origin[a,7]-origin[b,7]),rmse(temp),rmse(M[:,:7]),rmse(M[:,7:])])
 balance.append([method,scale,len(a),len(np.unique(g[a])),sum(labels[a]!=0),*np.median(v,axis=0)])
 for tag,sub in [('all',np.ones(len(a),bool)),('quiet',labels[a]==0),('moving',labels[a]!=0)]:
  if not np.any(sub):continue
  for name,z in pred.items():
   if '_' not in name:continue
   base=pred[name.split('_')[0]]; old=y-base; new=y-z
   u=np.column_stack([abs(y[a]-y[b]),abs(old[a]-old[b]),abs(new[a]-new[b]),abs(z[a]-base[a]-z[b]+base[b])])
   m=by(u[sub],g[a][sub]);delta=m[:,2]-m[:,1]
   rows.append([method,scale,tag,name,sum(sub),len(m),*m.mean(0),delta.mean(),*ci(delta),sum(delta<0)])
write('mech_balance',balance,'scope factor pairs groups moving history_kw response_kw initial_kw inlet_c proxy_kpa temperature_c speed_rpm pressure_kpa')
write('mech_pair',rows,'scope factor subset model pairs groups temp_absdiff base_mae mae correction delta low high wins')
print('matched complete')

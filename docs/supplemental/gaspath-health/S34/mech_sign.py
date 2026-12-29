"""Independent fixed-coefficient check; no grid search or new embeddings."""
from pathlib import Path
import numpy as np,pandas as pd,fcntl
D=Path('reports/s34_codex'); R=Path('runs/s34_codex'); S=Path('runs/s33_codex')
h=(R/'mechsign.lock').open('a');fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
def ci(z):
 draw=np.random.default_rng(4334).integers(len(z),size=(5000,len(z)))
 return np.quantile(z[draw].mean(1),[.025,.975])
d=[np.load('runs/s32_codex/input.npz'),np.load('runs/s32_codex/secondary.npz'),np.load(S/'third.npz')]
x,y,g,dp=[np.concatenate([z[k] for z in d]) for k in ('x','y','g','dp')]
p=np.r_[d[0]['p'],np.full(len(d[1]['y']),3),np.full(len(d[2]['y']),4)]
train=np.flatnonzero(p==0)
_,i,n=np.unique(g[train],return_inverse=True,return_counts=True)
wt=1/n[i]/len(n)
# Direct block conversion and recursion for the extra position only.
z=x[p==4].astype(float);f=z[:,:,0];V=[]
for t in (4,8,16,32):
 u=f.copy()
 for k in range(1,160):u[:,k]=u[:,k-1]*np.exp(-1/t)+f[:,k]*(1-np.exp(-1/t))
 V.append(.016*(u[:,-16:].mean(1)-u[:,56:64].mean(1)))
old=np.load(S/'design.npz')
B=np.vstack([old['B'],np.column_stack([f.reshape(-1,20,8).mean(2),z[:,:64,3].reshape(-1,8,8).mean(2),*V])])
U=np.vstack([old['u'],np.load(S/'thirdstate0.npz')['Y']])
ref=np.load(S/'replay.npz')
M=np.concatenate([x[:,:56,k].astype(float).reshape(-1,7,8).mean(2) for k in [1,2]],1)
grid=pd.read_csv(D/'mech_grid.csv'); before=pd.read_csv(D/'mech_effect.csv')
rows=[]
for base,X in [('filter',B),('prior',np.c_[B,U])]:
 resid=y-ref[base]
 alpha=grid.query("base==@base and channels=='joint' and selected==1").penalty.item()
 cx=X-np.average(X[train],weights=wt,axis=0)
 A=np.c_[np.ones(len(X)),cx/np.sqrt(np.average(cx[train]**2,axis=0,weights=wt)).clip(1e-6)]
 root=np.sqrt(wt)[:,None]
 coef=np.linalg.lstsq(root*A[train],root*M[train],rcond=1e-8)[0]
 F=M-A@coef
 F/=np.sqrt(np.average(F[train]**2,axis=0,weights=wt)).clip(1e-6)
 weights=wt
 for _ in range(10):
  Z=F[train]
  b=np.linalg.solve(Z.T@(weights[:,None]*Z)+np.eye(14)*(14*alpha),Z.T@(weights*resid[train]))
  weights=wt*np.minimum(1,.15/np.maximum(abs(resid[train]-Z@b),1.e-7))
 q=F@b
 deriv=np.where(resid==0,abs(q),-np.sign(resid)*q)
 shifts=np.column_stack([abs(resid-a*q)-abs(resid) for a in (.1,.25,.5,1)])
 assert np.min(shifts-deriv[:,None]*np.array([.1,.25,.5,1]))>=-1.e-10
 for phase in (1,2,3,4):
  for tag,sel in [('all',p==phase),('quiet',(p==phase)&(abs(dp)<60)),('moving',(p==phase)&(abs(dp)>=60)),('up',(p==phase)&(dp>=60)),('down',(p==phase)&(dp<=-60))]:
   chunk=np.column_stack([deriv,shifts])[sel]
   labels=g[sel]
   vals=np.stack([chunk[labels==j].mean(0) for j in np.unique(labels)])
   model=base+'_joint'
   rec=before.query("phase==@phase and subset==@tag and model==@model").delta.item()
   err=abs(rec-vals[:,-1].mean())
   assert err<1e-7
   rows.append([base,phase,tag,len(vals),vals[:,0].mean(),*ci(vals[:,0]),sum(vals[:,0]>0),*vals[:,1:].mean(0),err])
frame=pd.DataFrame(rows,columns='base phase subset groups derivative low high positive_groups tenth quarter half full error'.split())
assert np.isfinite(frame.select_dtypes('number')).all().all()
f=D/'mech_sign.tmp';frame.to_csv(f,index=False,float_format='%.10f');f.replace(D/'mech_sign.csv')
print(frame.query("subset=='all'").round(6).to_string(index=False))

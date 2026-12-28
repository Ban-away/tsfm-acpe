"""Paired rise/fall analysis on S26 windows. No model fits. Run from protected project root."""
from pathlib import Path
import pandas as pd,fcntl
D=Path('reports/s33_codex')
h=(Path('runs/s33_codex')/'match.lock').open('a')
fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
def write(key,rows,labels):
 f=pd.DataFrame(rows,columns=labels.split())
 assert len(f) and not f.isna().any().any()
 path=D/(key+'.tmp');f.to_csv(path,index=False,float_format='%.10f');path.replace(D/(key+'.csv'))
import numpy as np
from scipy.optimize import linear_sum_assignment
a=np.load('runs/s26_codex/aligned.npz');g=a['g'];p=a['f'];w=a['w'];t=a['t']
o=w[:,56:64].mean(1);m=w[:,-8:].mean(1);dp=m[:,1]-o[:,1];amp=abs(dp)
b=(amp>=60)&(amp<=600)
x=w[:,:,1]
S=np.sign(dp)
hist=(x[:,:64]-o[:,1,None]).reshape(len(g),4,16).mean(2)
traj=((x[:,64:]-o[:,1,None])/np.where(dp==0,1,dp)[:,None]).reshape(len(g),6,16).mean(2)
mid=o[:,1]+dp/2
def dist(I,J):
 i=I[:,None];j=J[None,:]
 gap=lambda v:abs(v[i]-v[j])
 return np.stack([gap(np.log(amp))/np.log(1.25),gap(mid)/150,gap(o[:,6])/2,gap(o[:,7])/.5,np.sqrt((gap(hist)**2).mean(2))/60,np.sqrt((gap(traj)**2).mean(2))/.30],2)
def match(k,dim,scale,hours=1.e6):
 pairs=[]
 for h in np.unique(g[p==k]):
  I=np.flatnonzero(b&(g==h)&(dp>0));J=np.flatnonzero(b&(g==h)&(dp<0))
  if not len(I) or not len(J):continue
  D=dist(I,J)[:,:,:dim]/scale;ok=(D<=1).all(2)&(abs(t[I,None]-t[J][None,:])<=3600*hours)
  i,j=linear_sum_assignment(np.where(ok,(D**2).sum(2),1e8))
  pairs.extend(zip(I[i[ok[i,j]]],J[j[ok[i,j]]]))
 return np.array(pairs,dtype=int).reshape(-1,2).T

r=np.load('runs/s32_codex/input.npz')
assert np.array_equal(g,r['g']) and np.array_equal(p,r['p']) and np.allclose(dp,r['dp'])
assert (np.diff(t)>=160).all() and np.isfinite(w).all()
assert np.max(abs(w[:,:,9]-w[:,:,-8:].mean(2)))<1e-7
assert len(set(g))==75 and [len(set(g[p==k])) for k in range(3)]==[28,17,30]
sel=np.flatnonzero(b)
temp=w[sel,:,9]
gas=w[sel,:,4]/np.sqrt((w[sel,:,6]+273.15)/288.15)
raw=np.stack([x[sel],gas,1000*w[sel,:,5],w[sel,:,2],w[sel,:,3],temp,w[sel,:,4]],2)
delta=raw[:,-8:].mean(1)-raw[:,56:64].mean(1)
first=raw[:,56:64].mean(1)
good=((abs(delta)>=2*raw[:,:64].std(1))&(abs(delta)>1.e-8))
cross=np.sign(delta[:,None,:])*(raw[:,64:]-first[:,None,:])>=.5*abs(delta[:,None,:])
cross=cross[:,:-2]&cross[:,1:-1]&cross[:,2:]
good&=cross.any(1)
T=cross.argmax(1)+1
lag=T-T[:,:1]
good&=good[:,:1]
assert np.allclose(delta[:,0],dp[sel])
assert np.allclose(raw[:,-16:,5].mean(1)-first[:,5],r['y'][sel])
score=delta/dp[sel,None]*100
common=good[:,[0,1,2,5]].all(1)&(score[:,[1,2,5]]>0).all(1)
labels=['power','corrected_speed','pressure','supply','vane','outlet','gas_speed']
orig=np.load('runs/s32_codex/route.npz')
pred={k:orig['fixed'+k][sel]-r['y'][sel] for k in ['prior','filter','random']}
pred['extra']=abs(pred['prior'])-abs(pred['filter'])
def summarize(up,dn,group):
 v=np.unique(group);n=len(v)
 z=np.stack([np.r_[up[group==q].mean(),dn[group==q].mean()] for q in v])
 a=z[:,0]-z[:,1]
 grid=np.random.default_rng(202633).integers(n,size=(5000,n))
 lo,hi=np.quantile(a[grid].mean(1),[.025,.975])
 vals=(sum(a)-a)/(n-1) if n>1 else a
 return [len(group),n,*z.mean(0),a.mean(),lo,hi,sum(a>0),min(vals),max(vals)]
def rms(a):return np.sqrt((a*a).mean(1))
if __name__=='__main__':
 balance=[];results=[];support=[];err=[]
 configs=[('level',2,1),('air',4,1),('history',5,1),('trajectory',6,1),('tight',6,np.array([1.,1.,1.,1.,2/3,2/3])),('wide',6,1.5)]
 for k in range(3):
  for tag,n,scale in configs:
   U,V=match(k,n,scale)
   assert len(U)==len(set(U))==len(set(V)) and (g[U]==g[V]).all() and (p[U]==k).all() and (p[V]==k).all()
   assert (dp[U]>0).all() and (dp[V]<0).all()
   j=np.searchsorted(sel,U);l=np.searchsorted(sel,V)
   G=g[U]
   L=np.column_stack([np.maximum(amp[U]/amp[V],amp[V]/amp[U]),abs(mid[U]-mid[V]),abs(o[U,6]-o[V,6]),abs(o[U,7]-o[V,7]),rms(hist[U]-hist[V]),rms(traj[U]-traj[V]),abs(t[U]-t[V])/3600])
   for m,name in enumerate(['power_ratio','middle','inlet','proxy','history','trajectory','hours_apart']):
    balance.append([k,tag,name,*np.quantile(L[:,m],[.5,.9,1])])
   support.append([k,tag,sum((dp>0)&b&(p==k)),sum((dp<0)&b&(p==k)),len(U),len(set(G)),max(np.unique(G,return_counts=True)[1])/len(G)])
   for ii,name in enumerate(labels):
    def put(metric,ar,ok):
     valid=ok[j]&ok[l]
     if valid.any():results.append([k,tag,name,metric,*summarize(ar[j][valid],ar[l][valid],G[valid])])
    if ii:
     put('per100',score[:,ii],np.ones(len(sel),bool))
     put('absolute',abs(delta[:,ii]),np.ones(len(sel),bool))
     put('vs_power',lag[:,ii],good[:,ii])
    else:put('half',T[:,0],good[:,0])
    if name=='outlet':
     put('vs_speed',T[:,5]-T[:,1],common)
     put('late_per100',100*r['y'][sel]/dp[sel],np.ones(len(sel),bool))
   if k:
    for name,v in pred.items():
     u=v if name=='extra' else abs(v)
     err.append([k,tag,name,*summarize(u[j],u[l],G)])
 cols='pairs runs up down delta low high positive_runs omit_low omit_high'
 write('match_response',results,'phase scheme variable metric '+cols)
 write('match_prediction',err,'phase scheme method '+cols)
 write('match_balance',balance,'phase scheme variable median p90 maximum')
 write('match_support',support,'phase scheme rise fall pairs runs largest_fraction')
 print('COMPLETE',len(results))

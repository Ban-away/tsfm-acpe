"""Causal replay using existing 64-min inputs. Aggregate-only outputs."""
from pathlib import Path
import numpy as np,pandas as pd,fcntl
D=Path('reports/s33_codex'); R=Path('runs/s33_codex')
def write(name,rows,keys):
 v=pd.DataFrame(rows,columns=keys.split())
 assert len(v) and v.notna().all().all() and np.isfinite(v.select_dtypes('number')).all().all()
 t=D/(name+'.tmp');v.to_csv(t,index=False,float_format='%.10f');t.replace(D/(name+'.csv'))
def wt(g):
 _,i,n=np.unique(g,return_inverse=True,return_counts=True)
 return 1/n[i]/len(n)
def avg(x,g):
 return np.stack([x[g==k].mean(axis=0) for k in np.unique(g)])
def wq(z,w,p):
 assert min(w)>0
 ix=np.argsort(z);w=w[ix]/w.sum()
 return z[ix[min(len(z)-1,np.searchsorted(w.cumsum(),p))]]
def ci(x):
 u=np.random.default_rng(202633).integers(len(x),size=(5000,len(x)))
 return np.quantile(x[u].mean(1),[.025,.975])
def sign(v):
 return np.sign(v[...,1])*np.where(v[...,0]*v[...,1]>0,np.min(abs(v),-1),0)
def robust(a,b,w):
 n=a.shape[1];pen=.01*np.eye(n);base=w
 for _ in range(10):
  M=a.T*w;r=np.linalg.solve(M@a+pen,M@b)
  w=base*np.minimum(1,.3/np.maximum(abs(b-a@r),1e-10))
 return r
def prepare():
 root=Path('runs/s31_codex')
 x=dict(np.load(root/'extend.npz'));s=np.load(root/'short.npz')
 v=np.load(root/'estimates.npz');G=np.flatnonzero(s['long']);g=x['g'];p=x['period'];a=x['step']
 t0=np.flatnonzero(a==0);ng=np.bincount(g)
 assert np.all(a==np.arange(len(g))-t0[g]) and np.all(p==p[t0[g]])
 assert np.all(np.diff(x['minute'])[np.diff(g)==0]==65)
 assert np.array_equal(np.bincount(p[t0[G]]),[28,17,30])
 z=x['y']-v['plain'];raw=x['y'];random=x['y']-v['random'];X=x['x'].mean(1)
 ww=pd.read_csv('reports/s32_codex/anchor_weights.csv').query("method=='plain_20_fit'").weight.to_numpy()
 assert len(ww)==20 and min(ww)>=0 and abs(ww.sum()-1)<1e-6
 F=z[t0[G,None]+np.arange(20)];V=F[:,:10].mean(1)
 ref=np.zeros(len(t0));ref[G]=V+np.clip(F@(ww/ww.sum())-V,-.4,.4)
 j=np.flatnonzero(np.isin(g,G)&(a>=31));use=j[a[j]>=32]
 tr=p[j]==0;train=wt(g[j[tr]])
 assert len(np.unique(g[j[tr]]))>0
 models={}
 def add(tag,h,lag,w,y):
  idx=j[:,None]-lag-np.arange(10)
  assert np.all(g[idx]==g[j,None]) and lag>h
  assert abs(w.sum(1)-1).max()<1e-6 and min(w.ravel())>=0
  now=y[j[:,None]-np.arange(h)].mean(1)
  vec=now-(w*y[idx]).sum(1)
  models[tag]=(h,lag,w,vec)
 def weights(h,lag,width=1,blend=.5):
  ix=j[:,None]-lag-np.arange(10)
  target=X[j[:,None]-np.arange(h)].mean(1)
  delta=X[ix]-target[:,None]
  sd=np.sqrt(train@(delta[tr]**2).mean(1))
  assert np.isfinite(sd).all() and min(sd)>0
  scores=-.5*np.sum((delta/sd/width)**2,2)
  sim=np.exp(scores-scores.max(1,keepdims=True));sim/=sim.sum(1,keepdims=True)
  return (1-blend)*.1+blend*sim
 w=weights(4,22)
 add('matched',4,22,w,z)
 add('linear',4,22,w,raw)
 add('random',4,22,w,random)
 add('equal',4,22,w*0+.1,z)
 add('equal_linear',4,22,w*0+.1,raw)
 add('pure',4,22,weights(4,22,blend=1),z)
 for width,label in [(.5,'narrow'),(2,'wide')]:add(label,4,22,weights(4,22,width),z)
 for h,lag in [(1,22),(8,22),(4,12)]:add('local%dlag%d'%(h,lag),h,lag,weights(h,lag),z)
 # Direct conditional regression with the same matched weights and raw inputs.
 B=X[j[:,None]-np.arange(4)].mean(1)-(w[:,:,None]*X[j[:,None]-22-np.arange(10)]).sum(1)
 C=B/np.sqrt(train@(B[tr]**2))
 y0=models['linear'][3];beta=robust(C[tr],y0[tr],train)
 add('regression',4,22,w,raw-X@(beta/np.sqrt(train@(B[tr]**2))))
 assert np.max(abs(models['regression'][3]-(y0-C@beta)))<1e-6
 models['level']=(1,0,None,z[j]-ref[g[j]])
 col=np.searchsorted(j,use[:,None]+np.arange(-1,1))
 assert np.array_equal(j[col],use[:,None]+np.arange(-1,1))
 Q={key:sign(v[3][col]) for key,v in models.items()}
 cal=p[use]==1;te=p[use]==2;gc=g[use[cal]]
 wtcal=wt(gc);threshold={k:wq(abs(u[cal]),wtcal,.99) for k,u in Q.items()}
 rows=[]
 for k,u in Q.items():
  for code,mask in [('cal',cal),('post',te)]:
   gr=g[use[mask]];f=u[mask];cut=threshold[k]
   rows.append([k,code,len(f),len(set(gr)),cut,*avg(np.column_stack([abs(f),abs(f)>cut,abs(f)>threshold['level']]),gr).mean(0)])
 write('slow_bg',rows,'method period positions runs cut mean_score fraction shared_fraction')
 return x,G,g,a,p,j,models,Q,use,threshold,ng,t0
def main():
 h=(R/'slow.lock').open('a');fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
 x,G,g,a,p,j,models,Q,use,threshold,ng,t0=prepare()
 rows=[];gains=[];diff=[];audit=[];bounds=[]
 for ramp in [24,6,48,72]:
  L=int(np.ceil(((ramp+12)*60+1)/65))
  assert L*65-1>=(ramp+12)*60
  start=np.concatenate([t0[k]+np.arange(32,ng[k]-L+1,L) for k in G])
  anchor=start[:,None]+np.arange(L)
  assert np.all(g[anchor]==g[start,None]) and np.all(np.diff(start)>=L)
  keep=p[start]==2;cal=p[start]==1
  ix=anchor[keep]
  gp=g[start[keep]];gc=g[start[cal]]
  assert len(set(gc)&set(gp))==0
  ids=np.searchsorted(use,anchor)
  assert np.array_equal(use[ids],anchor)
  ids2=np.searchsorted(j,ix[:,:,None]+np.arange(-1,1))
  assert np.array_equal(j[ids2],ix[:,:,None]+np.arange(-1,1))
  times=np.arange(L)*65+64
  plateau=np.flatnonzero((times-64)>=ramp*60)[0]
  assert np.all(x['minute'][anchor]-x['minute'][start,None]==times-64)
  iinput=np.arange(-40,L)
  profile=np.clip((iinput[:,None]*65+np.arange(64)+.5)/(ramp*60),0,1).mean(1)
  assert sum(profile[:40])==0 and profile[40+plateau]==1
  u=np.arange(L)[:,None]+np.arange(-1,1)+40
  wtpost=wt(gp);table={}
  audit.append([ramp,L,len(set(gc)),len(gc),len(set(gp)),len(gp),times[-1]/60])
  for key,(h0,lag,w,vec) in models.items():
   scores=Q[key][ids];orig=scores[keep];cut=threshold[key]
   y=vec[ids2]
   assert np.allclose(sign(y),orig)
   now=profile[u[:,:,None]-np.arange(h0)].mean(2)
   if lag:
    old=(profile[u[:,:,None]-lag-np.arange(10)][None,:,:,:]*w[ids2]).sum(-1)
    gain=now[None]-old
   else:gain=np.broadcast_to(now[None],y.shape)
   assert min(gain.ravel())>=-1e-7 and max(gain.ravel())<=1.000001
   gains.append([key,ramp,len(gp),len(set(gp)),*avg(np.column_stack([gain[:,plateau,1],gain[:,-1,1],gain[:,:,1].max(1)]),gp).mean(0)])
   rules=[('position',cut),('shared',threshold['level'])]
   if ramp==24:
    cutb=wq(abs(scores[cal]).max(1),wt(gc),.90)
    rules.append(('episode',cutb))
    bounds.append([key,len(gc),len(set(gc)),cutb,wt(gc)@(abs(scores[cal]).max(1)>cutb)])
   for rule,b in rules:
    quiet=abs(orig).max(1)<=b
    for amp in [.5,1.,2.]:
     observed=[]
     for sgn in [-1,1]:
      z=sign(y+sgn*amp*gain)
      fired=abs(z)>b
      first=fired.argmax(1);v=z[np.arange(len(z)),first]
      ok=quiet&(sgn*v>b)
      wrong=quiet&(sgn*v< -b)
      assert np.all((ok|wrong)==(quiet&fired.any(1)))
      observed.append(np.column_stack([ok,wrong,ok&(times[first]<=12*60),ok&(times[first]<=24*60),times[first]/60]))
     lo,hi=observed;pair=np.column_stack([~quiet,lo[:,0],hi[:,0],.5*(lo[:,0]+hi[:,0]),lo[:,0]*hi[:,0],.5*(lo[:,1]+hi[:,1]),.5*(lo[:,2]+hi[:,2]),.5*(lo[:,3]+hi[:,3])])
     z=avg(pair,gp)
     t=np.r_[lo[:,4],hi[:,4]];ww=np.tile(wtpost,2);hit=np.r_[lo[:,0],hi[:,0]]>0
     med=wq(t[hit],ww[hit],.5) if hit.any() else -1.
     rows.append([key,ramp,amp,rule,len(gp),len(set(gp)),b,*z.mean(0),sum(hit),med])
     table[key,rule,amp]=z
  for (key,rule,amp),z in table.items():
   if key!='matched':continue
   for control in ('level','equal','linear','regression','random'):
    for idx,what in [(0,'background'),(3,'response'),(4,'both'),(7,'by24')]:
     d=(z-table[(control,rule,amp)])[:,idx]
     diff.append([key,control,ramp,amp,rule,what,len(d),sum(d>0),d.mean(),*ci(d)])
 write('slow_replay',rows,'method ramp_h amp rule starts runs cut background minus plus response both wrong by12 by24 hits delay_h')
 write('slow_pair',diff,'method control ramp_h amp rule metric runs higher delta low high')
 write('slow_gain',gains,'method ramp_h starts runs plateau_start plateau_end peak')
 write('slow_scope',audit,'ramp_h length cal_runs cal_starts post_runs post_starts duration_h')
 write('slow_episode',bounds,'method cal_starts cal_runs cut cal_background')
 print('COMPLETE',len(rows))
if __name__=='__main__':main()

"""Rebuild S38 regression independently. All perturbations start at entry to the current segment."""
from pathlib import Path
import numpy as np,pandas as pd
D=Path('reports/s39_codex');R=Path('runs/s39_codex')
def write(k,rows,cols):
 f=pd.DataFrame(rows,columns=cols.split());assert len(f) and np.isfinite(f.select_dtypes('number')).all().all(),k
 f.to_csv(D/(k+'.csv'),index=False,float_format='%.11g')
def data():
 d=dict(np.load('runs/s38_codex/sample.npz'))
 s=d['i'];g=d['g'];h=d['h'];p=d['p']
 assert (np.diff(g)>=0).all() and np.array_equal(np.bincount(p),[9841,7995,18081])
 assert all(g[p==k].max()<g[p==k+1].min() for k in [0,1])
 assert np.allclose(h[:,-30:].mean(1),d['Z'])
 d['v']=d['guide'][:,-30:].mean(1)
 z=d['Z']/[1000.,10.,1.]-[5.,2.5,100.]
 d['Zc']=z
 d['base']=np.column_stack([z]+[z[:,j]*z[:,k] for j in range(3) for k in range(j,3)])
 d['start']=np.arange(len(g))-s
 assert np.all(g==g[d['start']])
 return d
def extra(d,v):return np.column_stack([d['base'],v,v*v,v[:,None]*d['Zc']])
def center(x,g):
 _,i,n=np.unique(g,return_inverse=True,return_counts=True)
 mu=np.zeros((len(n),x.shape[1]));np.add.at(mu,i,x)
 return x-(mu/n[:,None])[i],1/n[i]/len(n)
def solve(d,model,y,phase=0):
 sel=d['p']==phase;k=model.shape[1]
 x,w=center(np.column_stack([model,y])[sel],d['g'][sel])
 x=x*np.sqrt(w[:,None])
 return np.linalg.lstsq(x[:,:k],x[:,k:],rcond=None)[0]
def assoc(d):
 rows=[]
 for phase in (0,1,2):
  sel=d['p']==phase
  a=d['base'];r=np.column_stack([d['Y'][:,1],d['v']])
  z=r-a@solve(d,a,r,phase)
  v,w=center(z[sel],d['g'][sel])
  m=(v.T*w)@v
  beta=m[0,1]/m[0,0]
  if phase==0:locked=beta
  rows.append([phase,sum(sel),beta,m[0,1]/np.sqrt(m[0,0]*m[1,1]),20*beta])
 write('association',rows,'phase positions slope correlation angle20')
 return locked
def means(v,g):
 _,i,n=np.unique(g,return_inverse=True,return_counts=True)
 return np.bincount(i,weights=v)/n
def q99(u,g):
 _,i,n=np.unique(g,return_inverse=True,return_counts=True)
 w=1/n[i]/len(n);order=u.argsort()
 return u[order[np.searchsorted(w[order].cumsum(),.99-1e-12)]]
def score(prev,now):return np.maximum(np.minimum(prev,now),np.minimum(-prev,-now))
def mark(s,g):
 a=np.array([q99(z,g) for z in s.T])
 return a*q99((s/a).max(1),g)
def evaluation(d):
 ix=np.flatnonzero((d['i']>=49)&(d['p']>0));prior=d['start'][ix,None]+np.arange(-48,0)
 assert np.all(d['g'][prior]<d['g'][ix,None]) and (d['g'][prior]==d['g'][prior[:,:1]]).all()
 assert np.all(d['g'][ix]==d['g'][ix-1])
 return ix,prior,d['p'][ix]==1,d['g'][ix]
def monitor(d):
 b=d['base'];v=extra(d,d['v']);y=d['Y']
 fit=solve(d,b,y);full=solve(d,v,y)
 est=b@fit;theta=full[:,1]
 gpred=v@theta
 ix,prior,cal,g=evaluation(d)
 out=[]
 for j in range(2):
  raw=y-est
  if j:raw[:,1]=y[:,1]-gpred
  ref=raw[prior].mean(1)
  now=raw[ix]-ref;old=raw[ix-1]-ref
  s=score(old,now)
  lim=mark(s[cal],g[cal]);out.append((old,now,s,lim))
 return out,theta
def main():
 d=data();beta=assoc(d);ix,prior,cal,g=evaluation(d)
 test=~cal;gt=g[test];gc=g[cal];out,theta=monitor(d)
 assert len(gt)==16611 and len(gc)==7162
 original=pd.read_csv('reports/s38_codex/shaft.csv').set_index('condition')
 limits=[out[j][3] for j in range(2)]
 common=np.logical_and.reduce([(z[2][test]<=limit).all(1) for z in out for limit in limits])
 rows=[];hits={};bg={};nms=['plain','shaft']
 for j,(old,now,s,_) in enumerate(out):
  for k,lim in enumerate(limits+[np.array([limits[0][0],limits[1][1],limits[0][2]])]):
   mask=(s>lim).any(1);b=mask[test];rate=means(b,gt);c=means(mask[cal],gc).mean()
   bg[j,k]=rate
   for amp in [5.,10.,15.,20.,30.,40.]:
    v=[(~b)&(np.minimum(sg*old[test,1],sg*now[test,1])+amp>lim[1]) for sg in [-1,1]]
    h=.5*(v[0].astype(float)+v[1]);u=means(h,gt)
    hits[j,k,amp]=u
    if j==k and amp==20:
     ref=original.loc[nms[j]]
     assert abs(u.mean()-ref.shift_N)<1e-8 and abs(rate.mean()-ref.segment)<1e-8
     assert np.allclose(lim,ref[['limit_T','limit_N','limit_P']].values.astype(float),rtol=1e-8)
    rows.append([nms[j],(nms+['speed_only'])[k],amp,lim[1],c,len(b),b.sum(),b.mean(),rate.mean(),h.mean(),u.mean(),sum(common),means(common*h,gt).mean(),h[common].mean(),*map(lambda z:means(z,gt).mean(),v)])
 write('cross',rows,'estimate limits amplitude bound calibration windows backgrounds pooled_bg bg pooled_added added common_count common_added common_conditional negative positive')
 rng=np.random.default_rng(3901)
 boot=((rng.integers(0,30,(5000,10,1))+np.arange(3))%30).reshape(5000,30)
 rows=[]
 for amp in [5.,10.,15.,20.,30.,40.]:
  a,b,c,e=[hits[j,k,amp] for j,k in [(0,0),(0,1),(1,0),(1,1)]]
  for name,f in [('total',e-a),('threshold_first',b-a),('threshold_last',e-c),('estimate_first',c-a),('estimate_last',e-b),('threshold_mean',(e-c+b-a)/2),('estimate_mean',(c-a+e-b)/2),('interaction',e-b-c+a)]:
   z=f[boot].mean(1);rows.append([amp,name,f.mean(),*np.quantile(z,[.025,.975]),sum(f>0)])
 write('contrast',rows,'amplitude contrast delta lower upper positive_groups')
 # Counterfactual shifts on each candidate segment, never on the previous reference.
 rows=[]
 for j,(old,now,s,lim) in enumerate(out):
  pre=(s[test]>lim).any(1)
  v=d['v'];base=extra(d,v)@theta
  for k in (-1.,0.,.5,1.):
   u=[];a=[];r=[];review=[]
   for sign in (-1,1):
    da=sign*20*beta*k
    delta=sign*20-(extra(d,v+da)@theta-base if j else np.zeros_like(v))
    x=sign*(old[test,1]+delta[ix[test]-1])
    y=sign*(now[test,1]+delta[ix[test]])
    h=(np.minimum(x,y)>lim[1])&(~pre)
    u.append(means(h,gt));a.append(means(sign*delta[ix[test]],gt))
    r.append(means(sign*delta[ix[test]]<0,gt));review.append(means((np.maximum(np.minimum(x,y),np.minimum(-x,-y))>lim[1])&(~pre),gt))
   u=np.mean(u,0);a=np.mean(a,0)
   rows.append([nms[j],k,k*20*beta,a.mean(),np.mean(r),np.mean(review),u.mean(),*np.quantile(u[boot].mean(1),[.025,.975])])
 write('coupled',rows,'estimate multiplier angle_for_positive retained reversed any_new same_direction lower upper')
 # Confirmation only in the corrected-speed channel, no temperature or pressure budget.
 summary=[]
 for j,(old,now,s,lim) in enumerate(out):
  z=now[test,1];e=s[test,1];cut=q99(s[cal,1],gc)
  summary.append([nms[j],means(abs(z),gt).mean(),np.median(abs(z)),np.quantile(abs(z),.9),cut,means(e>cut,gt).mean(),means(e>lim[1],gt).mean()])
 write('width',summary,'estimate segment_abs pooled_median_abs pooled_q90_abs own_bound own_bg joint_speed_bg')
if __name__=='__main__':main()

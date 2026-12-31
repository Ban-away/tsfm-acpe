"""Frozen G0 check and one-step transfer diagnostic. No database access."""
from pathlib import Path
import hashlib, csv, os, sys
import numpy as np
from diagnostics import model,mad
from scipy.spatial import cKDTree
D=Path('reports/g0_codex'); out=Path('runs/g0_codex')
limits=np.array([200.,2.,.5])
def save(name,fields,rows):
 with (out/(name+'.csv')).open('x',newline='') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(fields.split());w.writerows(rows)
def median(v):return np.median(v,axis=0)
def neighborhood(x,g,tm,donors,query,cols=(0,1,2)):
 # Up to one match per earlier segment. Equal distance -> earlier observation.
 a=np.array(cols);w=limits[a]
 r=np.flatnonzero(donors);q=np.flatnonzero(query)
 assert len(q)>0 and len(r)>0 and tm[r].max()<tm[q].min() and not set(g[q])&set(g[r])
 tree=cKDTree(x[r][:,a]/w)
 candidates=tree.query_ball_point(x[q][:,a]/w,1+1e-10,p=np.inf)
 ix=np.full((len(g),3),-1,int)
 for i,c in zip(q,candidates):
  if not c:continue
  z=r[c];delta=abs(x[z][:,a]-x[i,a])/w
  sel=(delta<=1).all(1)
  z=z[sel];order=np.lexsort((tm[z],np.sum(delta[sel]**2,axis=1)))
  chosen=[];seen=set()
  for j in z[order]:
   if g[j] in seen:continue
   chosen.append(j);seen.add(g[j])
   if len(chosen)==3:break
  ix[i,:len(chosen)]=chosen
 return ix
def valid(ids):return ids[:,2]>=0
def cohort(g,mo,z):
 keep=np.array([k for k in np.unique(g[z]) if sum(z&(g==k))>=5])
 ok=z&np.isin(g,keep)
 months=[]
 for m in np.unique(mo[ok]):
  if sum(np.unique(g[ok&(mo==m)],return_counts=True)[1]>=3)>=2:months.append(m)
 return keep,ok,months
def summary(g,mo,tm,z):
 keep,ok,months=cohort(g,mo,z)
 valid=ok&np.isin(mo,months)
 return [z.sum(),len(np.unique(g[z])),len(np.unique(mo[z])),len(keep),ok.sum(),len(months),np.ptp(tm[valid])/1440 if valid.any() else 0]
def main():
 assert __debug__ and Path.cwd().resolve()==Path('/home/qy/weixw') and out.resolve()==Path.cwd()/out
 os.umask(0o077)
 src=Path('runs/s20_codex/stable.npz')
 assert hashlib.sha256(src.read_bytes()).hexdigest()=='32ae2a2a83d7a542115ccaa3d6939785e887848c00bde90db85237b6db5b3daa'
 with np.load(src) as f:
  a,h,T=f['a'],f['hist'],f['T']
 g,first,last,p,t=a.T
 mo=t.astype('datetime64[m]').astype('datetime64[M]').astype(int)
 fit,mid,test=[p==i for i in range(3)]
 assert (np.diff(t)>=65).all() and last[fit].max()<first[mid].min() and last[mid].max()<first[test].min()
 x=h[:,-30:,:3].mean(1);y=T.mean(1)
 early=neighborhood(x,g,t,fit,~fit);direct=valid(early)
 anchors=direct&mid
 assert sum(anchors)==259 and sum(direct&test)==51
 # quality check on the pre-existing diagnostics
 for phase,ms in [(1,mid),(2,test)]:
  kp,ok,mm=cohort(g,mo,direct&ms)
  with (out/'months.csv').open() as f:
   data=[r for r in csv.DictReader(f) if int(r['phase'])==phase]
  assert sum(bool(r['Mean exhaust (C)']) for r in data)==len(mm)
  assert sum(int(r['supported']) for r in data)==sum(direct&ms)
 vals=[['check',*summary(g,mo,t,anchors)],['direct',*summary(g,mo,t,direct&test)]]
 for key,a in [('without_power',(1,2)),('without_temp',(0,2)),('without_pressure',(0,1))]:
  z=valid(neighborhood(x,g,t,fit,test,a));assert np.all(z[test&direct])
  vals.append([key,*summary(g,mo,t,z)])
 A=cohort(g,mo,anchors)[0]
 H=mid&np.isin(g,A)
 ix=neighborhood(x,g,t,H,test);cover=valid(ix)
 assert not cover[~test].any() and len(A)==9
 for key,z in [('transfer',cover),('overlap',cover&direct),('new',cover&~direct)]:
  vals.append([key,*summary(g,mo,t,z)])
 print('coverage',vals,flush=True)
 m=cohort(g,mo,cover)[1]
 save('coverage','scope windows segments months eligible_segments eligible_windows eligible_months span_days',vals)
 if not m.any():
  print('No qualified segments. STOP');return
 # Scalar residual replay: predicted absolute level, not a change from window start.
 F=model(x,y[:,None],fit,g)[:,0]
 err=y-F
 with (out/'noise.csv').open() as f:
  rr=[row for row in csv.DictReader(f) if row['target']=='Mean exhaust (C)']
 for r in rr:
  q=direct&(p==int(r['phase']))
  z=[err[q&(g==k)] for k in cohort(g,mo,q)[0]]
  assert max(abs(median([mad(b) for b in z])-float(r['within_mad'])),abs(mad(np.array([median(b) for b in z]))-float(r['between_mad'])))<1e-8
 target=np.flatnonzero(cover);ids=ix[target];groups=g[target]
 assert (ids>=0).all() and (mid[ids]).all() and (np.diff(np.sort(g[ids],axis=1))>0).all()
 def estimate(e):
  adjusted=e.copy()
  for k in A:
   adjusted[g==k]-=median(e[anchors&(g==k)])
  return np.array([np.zeros(len(target)),np.median(e[ids],axis=1),np.median(adjusted[ids],axis=1)])
 pred=estimate(err)
 fake=err.copy();fake[test]=1.e5
 assert np.max(abs(pred-estimate(fake)))<1e-8
 resid=err[target]-pred
 names=['early_extrapolation','recent','transfer']
 metrics=[];compare=[];rates=[]
 for scope,z in [('eligible',m[target]),('all',np.ones(len(target),bool))]:
  keys=np.unique(groups[z]);idx=[z&(groups==k) for k in keys]
  seg=np.array([abs(resid[:,j]).mean(1) for j in idx])
  for l,name in enumerate(names):
   within=median([mad(resid[l,j]) for j in idx]) if scope=='eligible' else ''
   between=mad(np.array([median(resid[l,j]) for j in idx])) if len(idx)>1 else ''
   metrics.append([scope,name,len(idx),sum(z),seg[:,l].mean(),within,between])
  d=seg[:,2]-seg[:,1];lo=hi=''
  if len(keys)>=12:
   draws=np.random.default_rng(4601).integers(len(keys),size=(5000,len(keys)))
   lo,hi=np.quantile(d[draws].mean(1),[.025,.975])
  common=direct[target]&z
  gap=np.mean([np.mean(abs(pred[2,j&common])) for j in idx if (j&common).any()]) if common.any() else ''
  compare.append([scope,d.mean(),lo,hi,d.mean()/seg[:,1].mean(),common.sum(),gap])
  for k,w in [('after',test*1.),('before',(~fit)*1.),('ramp',np.clip((t-t[mid].min())/np.ptp(t[mid]),0.,1.))]:
   outshift=[]
   for sign in [-1.,1.]:
    e=err+w*sign
    outshift.append((e[target]-estimate(e)-resid)/sign)
   shifts=np.array(outshift)
   assert abs(shifts[:,0]-1).max()<1e-8
   if k=='before':assert max(abs(shifts[:,1]).max(),abs(shifts[:,2]-1).max())<1e-8
   if k=='after':assert abs(shifts-1).max()<1e-8
   for l,name in enumerate(names):
    r=np.array([shifts[:,l][:,j].mean(1) for j in idx]).mean(0)
    rates.append([scope,k,name,*r,r.mean()])
 print('MAE',metrics,'paired',compare,'retention',rates[:9])
 save('errors','scope method groups windows mae within between',metrics)
 save('paired','scope delta low high relative overlap_windows overlap_mean_gap',compare)
 save('retention','scope case method negative positive average',rates)
 print('CHECKED')
if __name__=='__main__':main()

"""Additional check only. Fuel and mechanical responses can absorb a genuine common change."""
from common26 import *
import json
def main():
 lockfile=lock('companion')
 d=data();j=np.load('runs/sec_v5/base.npz')['q'][d['ids']]
 N=Path('runs/minute_v1');key=json.load(open(N/'fields.json'))
 a=np.memmap(N/'minute.dat',dtype='float64',mode='r').reshape(-1,len(key))
 order=np.argsort(a[:,0]);ix=order[j[:,None]+np.arange(-29,1)]
 assert np.array_equal(a[ix[:,-1],0]+28860,np.load(R/'aligned.npz')['end'])
 def field(k):return a[ix,key.index('P%d_mean'%k)]
 t=(field(90)+field(94))*.5
 assert np.allclose(field(155).mean(1),d['Z'][:,0])
 X=np.stack([field(262)/np.sqrt((t+273.15)/288.15),field(60)*1000,field(86),field(487)],2)
 miss=(~np.isfinite(X)).sum((0,1))
 v=np.nanmean(X,1);assert np.isfinite(v).all()
 z=d['z'];g=d['grp'];f=d['period'];start=np.flatnonzero(d['step']==0)
 tr=f==0
 raw=np.column_stack([z,v])
 U=np.vstack([(raw[g==k]-raw[g==k].mean(0))/np.sqrt(sum(g==k)) for k in np.unique(g[tr])])
 coef=np.linalg.solve(U[:,:3].T@U[:,:3]+np.eye(3)*.001,U[:,:3].T@U[:,3:])
 sig=np.column_stack([d['r'],v-z@coef])
 # No response from the current segment beyond its first 48 endpoints.
 before=start[1:,None]+np.arange(-48,0);next0=start[1:,None]+np.arange(48)
 assert np.all(g[before]!=g[next0]) and np.all(g[before]==g[before[:,:1]]) and np.all(g[next0]==g[next0[:,:1]])
 delta=sig[next0].mean(1)-sig[before].mean(1)
 y=delta[:,0];fold=f[start[1:]]
 train=fold==0;cal=fold==1;late=fold==2
 assert (train.sum(),cal.sum(),late.sum())==(27,17,30)
 rows=[];effects=[];results={}
 for name,cols in [('uncorrected',[]),('shaft',[1,2]),('actuation',[3,4]),('combined',[1,2,3,4])]:
  correction=np.zeros(len(y));coef=np.zeros(4)
  if cols:
   x=delta[:,cols];sd=np.sqrt((x[train]**2).mean(0));u=x/sd
   b=np.linalg.solve(u[train].T@u[train]+.25*train.sum()*np.eye(len(cols)),u[train].T@y[train])
   correction=u@b;coef[np.array(cols)-1]=b/sd
  r=y-correction;results[name]=r;cut=np.max(abs(r[cal]))
  for label,ix in [('cal',cal),('late',late)]:
   v0=r[ix];clean=abs(v0)<=cut
   hit=np.mean([clean&(sign*(v0+sign*2)>cut) for sign in (-1,1)])
   rows.append([name,label,len(v0),abs(v0).mean(),np.median(abs(v0)),cut,(~clean).sum(),hit,*interval(abs(v0)-abs(y[ix]))])
  # A unit change is not a failure. Measures direct impact of using each auxiliary in the correction.
  for k,key in enumerate(['speed','pressure','fuel','vane']):
   step=np.sqrt(np.mean(delta[train,k+1]**2))
   effects.append([name,key,miss[k],step,coef[k],step*coef[k]])
 write('companion',rows,'method fold groups mae median_abs threshold background_groups directional low_vs_previous high_vs_previous')
 write('sensitivity',effects,'method response missing_minutes train_rms coefficient correction_per_rms')
 print('COMPLETE companion')
if __name__=='__main__':main()

from base24 import *
from monitor22 import quantile
S=Path('runs/s21_codex')
def build():
 a=dict(np.load(S/'base.npz'));g=a['grp'];f=a['period'];age=a['step']
 assert sum(len(set(g[f==p])) for p in (0,1,2))==len(set(g))
 A=np.column_stack([a['z'],a['temp']])
 by=[]
 for s in np.unique(g[f==0]):
  v=A[g==s]
  by.append((v-v.mean(0))/np.sqrt(len(v)))
 X=np.vstack(by)
 coef=np.linalg.solve(X[:,:3].T@X[:,:3]+np.eye(3)*.001,X[:,:3].T@X[:,3:])
 err=a['temp']-a['z']@coef
 for seg in np.unique(g):
  ix=g==seg;assert np.array_equal(age[ix],np.arange(ix.sum()))
  err[ix]-=err[ix][:48].mean(0)
 assert np.max(abs(a['err']-err.mean(1)))<1e-5
 j=np.flatnonzero((age>=48)&(f>0));prior=j[:,None]+np.arange(-48,0)
 assert (g[prior]==g[j,None]).all() and (age[prior]==age[j,None]+np.arange(-48,0)).all()
 q=np.exp(-.5*np.minimum(80,((a['dist'][j,None]-a['dist'][prior])**2).sum(2)))
 kernel=q/q.sum(1,keepdims=True)
 wt={'fixed':np.zeros_like(q),'rolling':np.ones_like(q)/48,'weighted20':kernel*.2}
 for name in ['bounded','tiny']:
  weights=[]
  for seed in [42,123,789]:
   m=np.load(S/('B0_'+name+'_'+str(seed)+'.npz'))
   assert np.array_equal(m['j'],j)
   weights.append(m['w20'])
  wt[name]=np.mean(weights,0)
  assert abs(wt[name][:,::-1].cumsum(1)).max()<.20001
 return a,j,prior,err,wt
def med(x):
 m=np.median(x,axis=-1,keepdims=True)
 return np.concatenate([m,x-m],axis=-1)
def statistic(x,rule):
 u=med(x)
 # Only the previous two points plus current are used, applied at every available endpoint.
 if rule=='median':u=np.median(np.lib.stride_tricks.sliding_window_view(u,3,axis=-2),axis=-1)
 return np.sign(u[...,1:,:])*np.minimum(abs(u[...,1:,:]),abs(u[...,:-1,:]))*(u[...,1:,:]*u[...,:-1,:]>0)
def main():
 guard=lock('long');a,j,prior,err,weights=build()
 trial=np.load(S/'trials.npz');A=trial['a'];t=trial['j'];p=trial['p']
 assert np.array_equal(j[np.searchsorted(j,t)],t)
 g=a['grp'][j];f=a['period'][j];step=a['step'][j]
 rows=[];bg=[];pairs=[];cache={}
 for tag,wt in weights.items():
  residual=err[j]-np.einsum('ij,ijk->ik',wt,err[prior])
  idx=np.searchsorted(j,t)
  impact=p[:,-1]-np.einsum('ij,ij->i',p[:,:-1],wt[idx])
  if tag in ('bounded','tiny','weighted20'):assert impact[p[:,-1]==1].min()>=.79999
  for rule in ['two','median']:
   span=2 if rule=='two' else 4
   st=np.zeros((len(j),9));st[span-1:]=statistic(residual,rule)
   valid=step>=51
   c=(f==1)&valid;b=(f==2)&valid
   z=abs(st)
   scale=np.array([quantile(x,g[c],.90) for x in z[c].T])
   cutoff=quantile((z[c]/scale).max(1),g[c],.99);cuts=scale*cutoff
   hit=(z>cuts).any(1)
   bg.append([tag,rule,sum(c),len(set(g[c])),sum(b),len(set(g[b])),meanby(hit[c],g[c]).mean(),meanby(hit[b],g[b]).mean(),meanby(z[b,0]>cuts[0],g[b]).mean(),meanby((z[b,1:]>cuts[1:]).any(1),g[b]).mean(),meanby(abs(residual[b]).mean(1),g[b]).mean(),cuts[0],np.median(cuts[1:])])
   cache[tag,rule,'bg']=meanby(hit[b],g[b])
   for hours in (0,24,72,168):
    take=np.flatnonzero(A[:,2]==hours)
    ii=np.array([np.flatnonzero(trial['k']==s) for s in take]);j0=idx[ii[:,0]]
    loc=j0[:,None]+np.arange(1-span,ii.shape[1])
    assert np.array_equal(loc[:,span-1:],idx[ii])
    seg=A[take,3]
    assert (g[loc]==seg[:,None]).all()
    base=residual[loc];gain=np.pad(impact[ii],((0,0),(span-1,0)))
    assert np.allclose(statistic(base,rule),st[idx[ii]])
    start=hours*2;end=start+144
    for cat in ['common','single']:
     samples=[]
     for sensor in range(8 if cat=='single' else 1):
      delta=np.ones(8) if cat=='common' else np.eye(8)[sensor]
      target=0 if cat=='common' else sensor+1
      for sign in (-1,1):
       r=statistic(base+gain[:,:,None]*sign*2*delta,rule)
       on=abs(r)>cuts
       good=(sign*r[:,:,target]>cuts[target])&(on.sum(2)==1)&~hit[idx[ii]]
       reverse=(-sign*r[:,:,target]>cuts[target])&~hit[idx[ii]]
       plate=good[:,start:end]
       samples.append(np.stack([good[:,start],plate.mean(1),plate[:,-1],plate.any(1),reverse[:,end:].any(1)],1))
     metrics=meanby(np.mean(samples,0),seg);retain=meanby(impact[ii[:,end-1]],seg)
     rows.append([tag,rule,hours,cat,len(ii),len(metrics),retain.mean(),*metrics.mean(0)])
     cache[tag,rule,cat+str(hours)]=metrics[:,1]
  print(tag,flush=True)
 for (tag,rule,task),q in cache.items():
  if tag=='bounded':
   for ref,k in [('weighted20',rule),('tiny',rule),('fixed',rule),('rolling',rule),('bounded','two')]:
    if ref!=tag or rule!=k:pairs.append([rule,task,ref,k,*ci(q,cache[ref,k,task])])
 write('long_bg',bg,'method rule calibration_points calibration_groups late_points late_groups calibration confirmation common local probe_mae common_cut median_probe_cut')
 write('long_effect',rows,'method rule rise_hours family replays groups retained first_fraction plateau_fraction last_fraction any_fraction reverse_after')
 write('long_gain',pairs,'rule metric reference ref_rule groups lower current comparator difference low high')
 print('COMPLETE')
if __name__=='__main__':main()

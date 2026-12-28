"""Cross-run transport of changes. Reference values have an explicit cut-off at the first day."""
from common26 import *
from scipy.spatial import cKDTree
def pull(M,idx):
 return np.take_along_axis(M,idx[:,:,None],axis=1)
def common_local(r):
 m=r.mean(axis=-1,keepdims=True)
 return np.column_stack([m,r-m])
def task():
 guard=lock('reference')
 from slow24 import build
 a,j,previous,e,weights=build()
 f=a['period'];g=a['grp'];age=a['step'];x=a['dist'];z=a['z'];T=a['temp']
 tr=f==0; old=np.unique(g[tr]);assert len(old)==28 and len(set(g[tr])&set(g[~tr]))==0
 assert np.max(np.flatnonzero(tr))<np.min(np.flatnonzero(~tr))
 # Same fixed-effect condition slopes as S21/S24, reconstructed and verified.
 v=np.column_stack([z,T])
 U=np.vstack([(v[g==p]-v[g==p].mean(0))/np.sqrt(sum(g==p)) for p in old])
 B=np.linalg.solve(U[:,:3].T@U[:,:3]+np.eye(3)*.001,U[:,:3].T@U[:,3:])
 C=T-z@B
 origin=np.arange(len(g))-age;starts=np.unique(origin)
 ref=starts[:,None]+np.arange(48)
 assert (g[ref]==g[starts,None]).all() and (origin[j]+47<j).all()
 gid=np.searchsorted(starts,origin)
 initial=C[ref].mean(1)
 assert np.max(abs(C-initial[gid]-e))<1e-6
 # Independent levels: one reference per earlier run, and paired, within-run changes.
 target=np.flatnonzero(~tr);n=len(target)
 values=np.empty((n,len(old),8));rad=np.empty((n,len(old)));hist=np.empty_like(rad)
 h=np.load(S/'enc0.npz')['q'];assert h.shape==(len(g),96)
 for col,p in enumerate(old):
  ix=np.flatnonzero(g==p)
  d,loc=cKDTree(x[ix]).query(x[target],k=3,workers=1)
  k=ix[loc]
  assert tr[k].all()
  rad[:,col]=d[:,-1];values[:,col]=np.median(C[k],1)
  hist[:,col]=np.sqrt(np.mean((h[target]-np.median(h[k],1))**2,1))
 rel=np.searchsorted(target,j)
 anchors=np.searchsorted(target,ref[f[starts]>0])
 assert np.all(target[anchors]==ref[f[starts]>0])
 g0=np.searchsorted(np.unique(g[target]),g[j]);assert np.array_equal(g[target[anchors[:,0]]][g0],g[j])
 distance=rad[rel]; radius0=np.quantile(rad[anchors],.75,axis=1)[g0]
 pair=np.maximum(distance,radius0)
 Y=values[rel]-values[anchors].mean(1)[g0]
 trajectory=hist[rel]+hist[anchors].mean(1)[g0]
 assert np.all(np.isfinite(trajectory))
 baseline=np.median(by(C[tr],g[tr]),0)
 def transport(rank):
  chosen=np.argsort(rank,axis=1,kind='stable')[:,:5]
  profiles=pull(Y,chosen)
  return np.median(profiles,1)
 geometry=transport(pair)
 dynamic=transport(pair+.5*trajectory)
 idx=np.argsort(distance,axis=1,kind='stable')[:,:5]
 near=pull(values[rel],idx)
 absolute=np.median(near,1)
 # Attenuate corrections when no third independent historical run supports both states.
 r3=np.sort(pair,1)[:,2];conf=1/np.maximum(1,r3)**2
 W=weights['bounded'];assert abs(W[:,::-1].cumsum(1)).max()<.20001
 recent=np.einsum('ij,ijk->ik',W,e[previous])
 effects=dynamic*conf[:,None]
 # Apply bounded recent correction to the same transported residual coordinate.
 # The first day is kept in its original coordinates; no post-day data re-enter that anchor.
 offset=np.zeros_like(e);offset[j]=effects
 adapted=e[j]-effects-np.einsum('ij,ijk->ik',W,e[previous]-offset[previous])
 preds={'global':C[j]-baseline,'cross':C[j]-absolute,'first':e[j],'bounded':e[j]-recent,
        'geometry':e[j]-geometry,'context':e[j]-dynamic,'shrink':e[j]-effects,'transport':adapted}
 spread=np.median(abs(near.mean(2)-absolute.mean(1)[:,None]),1)
 bands={'all':np.ones_like(r3,dtype=bool),'supported':r3<=1,'weak':r3>1}
 stats=[];support=[];compare=[]
 for fold in (1,2):
  b=(f[j]==fold)&(age[j]>=51)
  for key,sel in bands.items():
   ok=b&sel;q=g[j][ok]
   if not ok.any():continue
   support.append([fold,key,b.sum(),len(q),len(set(q)),by(sel[b],g[j][b]).mean(),np.median(r3[ok]),np.median(spread[ok]),np.mean((distance[ok]<=1).sum(1)>=3)])
   losses={}
   for name,P in preds.items():
    u=P[ok];dev=common_local(u)
    L=by(np.column_stack([abs(dev[:,0]),abs(dev[:,1:]).mean(1),abs(u).mean(1)]),q)
    losses[name]=L
    stats.append([fold,key,name,len(q),len(L),*L.mean(0),np.quantile(abs(dev[:,0]),.95)])
   for a1,b1 in [('cross','global'),('geometry','first'),('context','geometry'),('shrink','first'),('transport','bounded'),('transport','shrink')]:
    for k,item in enumerate(['common','local','total']):
     diff=losses[a1][:,k]-losses[b1][:,k]
     compare.append([fold,key,a1,b1,item,len(diff),sum(diff<0),diff.mean(),*interval(diff)])
 write('conditions',support,'fold stratum possible points groups coverage median_radius disagreement level_supported')
 write('levels',stats,'fold stratum method points groups common local total common_p95')
 write('paired',compare,'fold stratum method baseline component groups improved difference low high')
 save(R/'reference.npz',j=j,r3=r3,W=W,**preds)
 print('COMPLETE',len(j),len(old))
if __name__=='__main__':task()

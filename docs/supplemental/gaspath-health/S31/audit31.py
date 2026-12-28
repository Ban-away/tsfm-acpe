"""Shared-shift intervention, support, direct transfer and within-run evidence."""
from recoverfit31 import *
from scipy.spatial import cKDTree
def coverage(d,vec):
 folds=d['period'];c=np.load('runs/sec_v5/base.npz');cuts=np.load('runs/sec_v5/selected.npz')['cuts']
 q=c['q'][c['last']<cuts[1]];x=c['x'];s=c['s'][c['last']<cuts[1]]
 ok=np.ptp(x[q[:,None]+np.arange(-29,1),1],1)<50
 a,n=np.unique(s[ok],return_counts=True);sel=ok&np.isin(s,a[n>=12]);w=q[sel,None]+np.arange(-4,1)
 centers=x[w,1:].mean(1)
 scale=np.array([200,2,.5]);tree=cKDTree(centers/scale)
 u=d['X'][:,:,:3]*d['sd'][:3]+d['mu'][:3]
 rows=[];phase=layout(d)
 for label in ('prior','next','late'):
  i,j=phase[label]
  both=np.concatenate([u[i],u[j]],1);z=both[:,:,0]
  inside=(z.min(1)>=centers[:,0].min())&(z.max(1)<=centers[:,0].max())
  near=np.mean(tree.query(both/scale,workers=1)[0]<=1,axis=1)>=.90
  for ph,k in [('cal',1),('post',2)]:
   for subset,pick in [('range',inside),('close',near)]:
    for side,v in [('pass',pick),('outside',~pick)]:
     a=v&(folds[j]==k)
     if not a.any():continue
     for name in ['previous','paired_tangent','paired_plain','stop_constant','stats3','paired_random']:
      r=d['y']-vec[name];diff=r[j[a]]-r[i[a]]
      rows.append([label,ph,subset,side,name,len(diff),diff.mean(),abs(diff).mean(),sum(abs(diff)>2)])
 write('range',rows,'subset phase check stratum method pairs bias mae above2')
def support(d,vec):
 x=(d['X']*d['sd']+d['mu']).mean(1)
 p=d['period'];g=d['group']
 a=d['a'];b=d['b'];U=x[b]-x[a];v=U[p[b]==0]
 coef=np.linalg.solve(v[:,:3].T@v[:,:3]+np.eye(3)*.0001,v[:,:3].T@v[:,3:])
 h=x[:,3:]-x[:,:3]@coef
 def shift(z):return np.column_stack([abs(z[:,:2]),np.std(z[:,2:],axis=1)])
 limits=shift(h[b]-h[a])[p[b]==0]
 normal=d['y']-vec['paired_tangent'];rows=[];exam=[]
 for case in ('prior','late'):
  i,j=layout(d)[case];V=h[j]-h[i];r=normal[j]-normal[i]
  for quantile in (.90,.95):
   cutoff=np.quantile(limits,quantile,axis=0)
   main=shift(V)<=cutoff
   for name,k in [('cal',1),('post',2)]:
    ok=p[j]==k
    for key,gate in [('shaft',main[:,:2].all(1)),('local',main[:,2]),('all',main.all(1)),('majority',main.sum(1)>=2)]:
     approved=ok&gate;loss=np.sum(abs(r[approved]))
     rows.append([case,name,quantile,key,*cutoff,ok.sum(),approved.sum(),loss,sum(abs(r[approved])>2)])
    for mode in ('common','single','companion','common_companion'):
     for amp in (2.,4.):
      tests=[]
      for sign in (-1,1):
       for index in (range(8) if mode=='single' else range(1)):
        z=V.copy();dtemp=np.zeros((len(z),8))
        if mode=='single':dtemp[:,index]+=sign*amp
        if mode in ('common','common_companion'):dtemp+=sign*amp
        z[:,2:]+=dtemp-dtemp.mean(1,keepdims=True)
        if mode in ('companion','common_companion'):z[:,:2]+=sign*cutoff[:2]
        score=r+dtemp.mean(1);changed=(shift(z)<=cutoff).sum(1)>=2
        if mode=='common':assert np.array_equal(changed,main.sum(1)>=2)
        tests.append([np.mean(changed[ok]!=(main.sum(1)[ok]>=2)),np.mean(changed[ok]),np.mean(sign*(score-r)[ok])])
      exam.append([case,name,quantile,mode,amp,ok.sum(),*np.mean(tests,0)])
 write('companion',rows,'subset phase quantile gate speed_limit pressure_limit shape_limit runs comparable sum_abs above2')
 write('stress',exam,'subset phase quantile type amp runs gate_change pass_rate score_shift')
def decompose():
 d=load();models=dict(np.load(R/'corrections.npz'));s=d['start'];e=d['end'];p=d['period'][s];rows=[];scenes=[]
 for name in ('previous','tangent','plain','physical'):
  y=d['y']-models[name]
  for count in (1,2,3,5):
   for label,fold in [('cal',1),('post',2)]:
    j=np.where(p==fold)[0];groups=j[:,None]+np.arange(1-count,1);a=s[groups];b=e[groups];c=e[groups-1]
    # Every old endpoint is strictly earlier than the first endpoint in the following group.
    assert (c<a).all()
    internal=(y[b]-y[a]).sum(1);gap=(y[a]-y[c]).sum(1);total=y[b[:,-1]]-y[c[:,0]]
    assert max(abs(internal+gap-total))<1.e-7
    for rule,v in [('operating',internal),('interval',gap),('total',total)]:
     rows.append([name,count,label,rule,len(v),abs(v).mean(),np.median(abs(v)),sum(abs(v)>2),sum(abs(v)>4)])
    # Linear change over monitored half-hour units only. The first and last 24h can overlap in a short segment.
    N=d['age'][b]+48
    offset=(np.cumsum(N,1)-N);T=N.sum(1,keepdims=True)
    for cause in ('before_all','at_gap','running','mixed'):
     if cause=='running' or cause=='mixed':
      u=(offset+24)/T;v=(offset+N-24)/T
      if cause=='mixed':u=.5*u+.5;v=.5*v+.5
     else:u=v=np.ones_like(N,dtype=float)
     start=np.ones(len(j)) if cause=='before_all' else np.zeros(len(j))
     prior=np.column_stack([start,v[:,:-1]])
     x=(v-u).sum(1);m=(u-prior).sum(1);assert np.max(abs(x+m-(v[:,-1]-start)))<1.e-9
     scenes.append([name,count,label,cause,len(x),x.mean(),m.mean(),(x+m).mean()])
 write('ledger',rows,'method distance phase source runs mae median_abs above2 above4')
 write('partition',scenes,'method distance phase onset runs internal between total')
def main():
 h=lock('audit');d=dict(np.load(R/'short.npz'));vec=dict(np.load(R/'recfit.npz'))
 coverage(d,vec);support(d,vec);decompose()
 print('COMPLETE')
if __name__=='__main__':main()

from common9 import *
from common19 import write
from scipy.optimize import linear_sum_assignment
R=Path('runs/s19_codex');D=Path('reports/s19_codex')
def main():
 m=pd.read_pickle('runs/sec_v4/minmask.pkl')
 focus=m.segment.values[int(np.load('runs/s18_codex/focused_seconds.npz')['anchor'])]
 # Last 30 minutes at stable power with no command change during the previous 64 minutes.
 k=I[(s!=focus)&settled]
 keep=[]
 for j in np.array_split(k,25):
  w=q[j,None]+np.arange(-29,1)
  pw=x[w,1];cmd=x[q[j,None]+np.arange(-63,1),0]
  use=(np.ptp(cmd,1)<.1)&(np.ptp(pw,1)<=50)&(np.max(aux[w,2],1)<=100)&(np.ptp(x[w,2],1)<=1)&(np.ptp(x[w,3],1)<=.5)
  keep.append(j[use])
 pool=np.concatenate(keep)
 # Deterministic time thinning, at least six hours per segment.
 ids=[]
 for j in pool:
  if not ids or s[j]!=s[ids[-1]] or tm[j]-tm[ids[-1]]>=360:ids.append(j)
 ids=np.array(ids);g=s[ids]
 w=q[ids,None]+np.arange(-29,1)
 z=np.column_stack([np.mean(x[w,1:],1),np.mean(y[w,1:3],1)])
 T=np.mean(y[w,:1]+y[w,3:],1)
 assert np.isfinite(z).all() and np.isfinite(T).all()
 with np.load(R/'set96.npz') as data:
  when=data['a'][:,0];names=data['cols'][10:]
 unix=(tm[ids]-480)*60
 hit=(unix[:,None]-29*60<=when[None,:]+96)&(unix[:,None]+59>=when[None,:]-64)
 clean=~hit.any(1)
 cov=[];rows=[];balance=[]
 for p,m0 in enumerate([fit,cal,te]):
  m1=m0[ids];a=m1&clean
  cov.append([p,m0[pool].sum(),m1.sum(),(m1&~clean).sum(),a.sum(),len(set(g[a]))])
 for p,mask in enumerate([fit,cal]):
  l=np.flatnonzero(mask[ids]&clean);r=np.flatnonzero(te[ids]&clean)
  for kind,limits in [('environment',[200,2,.5]),('mechanical',[200,2,.5,40,15])]:
   yh=len(limits);u=abs(z[l,None,:yh]-z[None,r,:yh])/limits
   C=np.where(np.max(u,axis=2)<=1,(u**2).sum(2),1e6)
   for method in ['window','segment']:
    if method=='segment':
     a1,ix=np.unique(g[l],return_inverse=True);a2,iy=np.unique(g[r],return_inverse=True)
     B=np.full((len(a1),len(a2)),1.e6)
     np.minimum.at(B,(ix[:,None],iy[None,:]),C)
     b,c=linear_sum_assignment(B)
     pairs=[np.argwhere((ix[:,None]==e)&(iy[None,:]==f)&(C==B[e,f]))[0] for e,f in zip(b,c) if B[e,f]<1e5]
     if not pairs:continue
     j,h=np.array(pairs).T
    else:
     j,h=linear_sum_assignment(C);valid=C[j,h]<1e5;j=j[valid];h=h[valid]
    a=l[j];b=r[h]
    if not len(a):continue
    if method=='segment':assert len(set(g[a]))==len(a)==len(set(g[b]))
    balance.append([p,kind,method,len(a),len(set(g[a])),len(set(g[b])),*np.median(abs(z[a]-z[b]),0)])
    for c,name in enumerate(names):
     others=np.arange(8)!=c
     for label,y0 in [('median',T[:,c]-np.median(T[:,others],1)),('mean',T[:,c]-T[:,others].mean(1)),('raw',T[:,c])]:
      diff=y0[b]-y0[a]
      rows.append([p,kind,method,int(name),label,len(a),np.median(y0[a]),np.median(y0[b]),np.median(diff),sum(diff>0),sum(diff<0),*np.quantile(diff,[.25,.75])])
 write('stable_count',cov,'partition candidates sampled overlap kept segments')
 write('stable_balance',balance,'earlier match unit pairs earlier_segments later_segments power inlet proxy speed pressure')
 write('stable',rows,'earlier match unit channel reference pairs previous later paired_difference higher lower q25 q75')
 print('COMPLETE')
if __name__=='__main__':main()

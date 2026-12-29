"""Disjoint episodes ending on the half hour. No ranking by power or response."""
from common46 import *
from split45 import apply
def main():
 hold=lock('clock')
 q=np.load('runs/s36_codex/bench.npz');old=np.load('runs/s45_codex/path.npz')
 cut=np.quantile(np.ptp(q['x'][q['p']==1,:,0].astype(float),1),.99)
 m=pd.read_pickle('runs/sec_v4/minmask.pkl')
 import time
 starts=[];ph=[];group=[];ids=[]
 for phase in range(4):
  ii=np.unique(q['g'][q['p']==phase]);ids.append(ii)
  for k,a in m[m.usable&m.segment.isin(ii)].groupby('segment'):
   t=a.index.to_numpy(dtype='datetime64[s]').astype(int)
   assert (np.diff(t)==60).all()
   u=np.arange(((t[0]+800+1799)//1800)*1800,t[-1]+61,1800)-800
   starts.extend(u);group.extend([k]*len(u));ph.extend([phase]*len(u))
 g=np.array(group);p=np.array(ph);s=np.array(starts);n=len(s)
 assert s[p==0].max()+800<=s[p==1].min() and s[p==1].max()+800<=s[p>=2].min()
 assert np.diff(np.sort(s)).min()>=1800
 minute=m.index.to_numpy(dtype='datetime64[m]').astype(int)
 pos=s[:,None]//60+np.arange(14)
 j=np.searchsorted(minute,pos)
 assert (minute[j]==pos).all() and m.usable.values[j].all() and np.array_equal(m.segment.values[j],np.repeat(g[:,None],14,1))
 if (R/'episodes.npz').exists():
  v=data();orig=p.copy()
  assert np.all(np.isin(v['t'],s)) and len(v['t'])==len(set(v['t']))
  x=v['x'];p=v['p'];active=v['active'];g=v['g'];e=x[:,:,1:]-v['driver']
  assert cut==v['cut']
 else:
  x=np.empty((n,800,4),'f');c=np.zeros((n,3));seen=np.zeros(n,int);ok=np.zeros(n,bool)
  for path in sorted(Path('runs/s23_codex/monthly').glob('??????.npy')):
   a=np.load(path,mmap_mode='r')
   pick=np.flatnonzero((s+799>=a[0,0])&(s+799<=a[-1,0]))
   if not len(pick):
    suffix=np.array(a[-800:]);continue
   if 'suffix' in locals():a=np.concatenate([suffix,a])
   suffix=np.array(a[-800:]);t=a[:,0].astype(int)
   for off in range(0,len(pick),128):
    ix=pick[off:off+128];dt=np.arange(800)
    block=a[(np.searchsorted(t,s[ix])[:,None]+dt).clip(0,len(t)-1)]
    good=(block[:,:,0]==s[ix,None]+dt)&np.isfinite(block).all(-1)&(block[:,:,2]>=1200)&(block[:,:,5]>=10000)&(block[:,:,10]>=7000)
    ok[ix]=good.all(1);seen[ix]+=1
    T=block[:,:,7:9].mean(2)
    z=np.stack([block[:,:,2],block[:,:,5]/np.sqrt((T+273.15)/288.15),block[:,:,6]*1000,block[:,:,-8:].mean(2)],2)
    c[ix]=np.stack([block[:,312:320,2].mean(1),T[:,312:320].mean(1),block[:,312:320,9].mean(1)],1)
    x[ix]=z-z[:,312:320].mean(1,keepdims=True)
  assert seen.max()==1
  orig=p.copy();x=x[ok];c=c[ok];p=p[ok];s=s[ok];g=g[ok]
  assert np.isfinite(x).all()
  d={'x':x,'c':c};driver=np.zeros((len(p),800,3),'f')
  folds=np.where(p==0,np.searchsorted(ids[0],g)%4,4)
  for j in range(5):
   select=np.flatnonzero(folds==j)
   for start in range(0,len(select),128):
    z=select[start:start+128]
    driver[z]=apply(d,z,old['K'][j],old['B'][j])
  e=x[:,:,1:]-driver
  active=np.ptp(x[:,312:,0].astype(float),axis=1)>cut
  save('episodes',x=x,c=c,g=g,p=p,t=s,driver=driver,folds=folds,active=active,cut=cut)
 rows=[];pairs=[]
 for i,name in enumerate(PH):
  pick=p==i;hi=pick&active
  rows.append([name,sum(orig==i),sum(pick),len(set(g[pick])),sum(hi),len(set(g[hi])),sum(orig==i)-sum(pick),cut])
  if i>0:continue
  for key,sel in [('all',pick),('active',hi),('regular',pick&~active)]:
   for a in [16,96]:
    z=e[sel,320:].astype(float).reshape(sum(sel),-1,a,3).mean(2)
    for k in range(3):pairs.append([key,'NPT'[k],a,z.shape[1],*effect(z[:,:,k],g[sel])])
 write('clock',rows,'phase candidates windows groups active activegroups excluded cut')
 write('dependence',pairs,'subset channel seconds blocks adjacent far effective sd_mean mean_sd')
 print('ready',len(p))
if __name__=='__main__':main()

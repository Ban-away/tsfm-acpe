"""Rebuild observations without the rolling feature index. Audit all endpoints and all five seeds."""
from base42 import *
from matched37 import minute
def main():
 d=data();m,V=minute()
 tm=m.index.values.astype('datetime64[s]').astype(np.int64)
 tails=np.load('runs/s26_codex/aligned.npz')['end']
 ref=np.load('runs/s38_codex/sample.npz')
 g=d['g'];p=d['p'];x=d['x'];y=d['y'];pos=d['pos']
 assert np.array_equal(np.bincount(p),[9085,7536,17271])
 assert np.array_equal(p,np.searchsorted([28,45],g,side='right'))
 assert np.all(np.diff(g)>=0)
 full=ref['g'];segments=np.unique(full)
 assert len(segments)==75 and np.all(np.diff(full)>=0)
 t=(V(90)+V(94))*.5
 raw=np.column_stack([V(155),t,V(66),np.mean([V(i) for i in [220,221,222,223,224,227,228,229]],0),V(262)*np.sqrt(288.15/(t+273.15)),V(60)*1000])
 xx=[];yy=[];normal=np.zeros((9,9));rhs=np.zeros((9,3))
 for k,orig in enumerate(segments):
  q=np.flatnonzero(full==orig);a=np.searchsorted(tm,tails[q[0]]-1800);b=a+len(q)*30
  assert np.array_equal(tm[a:b],np.arange(tails[q[0]]-1800,tails[q[-1]],60))
  assert np.all(m.usable.values[a:b]) and np.all(m.segment.values[a:b]==orig)
  series=raw[a:b];r=series.reshape(-1,10,6).mean(1)
  u,v,w=(r[:,:3]/[1000,10,1]-[5,2.5,100]).T
  X=np.c_[u,v,w,u*u,u*v,u*w,v*v,v*w,w*w];Y=r[:,3:]
  if k<28:
   F=X-X.mean(0);normal+=F.T@F/len(F);rhs+=F.T@(Y-Y.mean(0))/len(F)
  xx.append(X);yy.append(Y)
  assert np.array_equal(pos[g==k],np.arange(15,len(q)-12))
  assert np.array_equal(np.flatnonzero(full==orig)[15:-12],d['ix'][g==k])
  assert np.array_equal(np.ptp(series[:,0].reshape(-1,30),1)[15:-12]>=50,d['move'][g==k])
 beta=np.linalg.solve(normal,rhs)
 checks=[]
 def check(tag,v,b,eps=1.e-7):
  e=np.max(np.abs(v-b));assert e<eps,(tag,e);checks.append([tag,np.size(b),e])
 check('coefficients',beta,d['coef'])
 past=[];targets=[]
 for k,(X,Y) in enumerate(zip(xx,yy)):
  r=Y-X@beta;r-=r[:36].mean(0)
  for end in range(48,len(r)-35,3):
   past.append(r[end-48:end]);targets.append(r[end:end+36].reshape(6,6,3).mean(1)[[0,2,5]])
 x2=np.stack(past);y2=np.stack(targets)
 check('history',x2,x);check('truth',y2,y)
 test=p==2;cal=p==1
 now=x2[:,-6:,:].reshape(-1,2,3,3).mean(2)[:,:,[0,2]]
 s=np.where(np.prod(now,axis=1)>0,abs(now).min(1),-abs(now).min(1))
 def cut(v):
  z=v[cal];h=g[cal];a=z.argsort();bins=np.bincount(h)
  return z[a[(np.cumsum(1/bins[h[a]])>=.99*17-1.e-10).argmax()]]
 b=np.array([cut(q) for q in s.T]);L=b*cut((s/b).max(1))
 cfg=pd.read_csv(D/'confirmation.csv').iloc[0]
 check('limits',L,np.array([cfg['T'],cfg['P']]))
 # At a strict boundary independent arithmetic may differ at roundoff.
 s0=np.minimum(abs(d['x'][:,-6:-3].mean(1)),abs(d['x'][:,-3:].mean(1)))[:,[0,2]]
 on=(s>L+1e-9)
 assert np.all(abs(s0[on]-s[on])<1.e-7)
 f=on.any(1);first=f&np.r_[True,(np.diff(g)!=0)|~f[:-1]]
 assert sum(f&test)==399 and sum(f&cal)==5 and sum(first&test)==26
 def truth(z):return ((z[:,-1,[0,2]]*np.sign(now[:,1])>L)&on).any(1)
 assert sum(truth(y2)&test)==325 and sum(truth(y2)&first&test)==6
 rows=[]
 for label,q in [('all',test),('other',test&~d['case']),('moving',test&d['move'])]:
  chosen=q&first;left=chosen&(pos==15);obs=truth(y2)
  rows.append([label,int(chosen.sum()),int(left.sum()),sum(chosen&obs),sum(chosen&~left),sum(chosen&~left&obs)])
 table('onsets',rows,'subset first truncated retained interior interior_retained')
 rb=pd.read_csv(D/'robust.csv');ev=pd.read_csv(D/'persistence.csv')
 for model in rb[(rb.subset=='all')&(rb.fits==5)].method:
  agg=[];pr=[]
  for seed in range(420,425):
   with np.load(R/f'rel_{model}_{seed}.npz') as f1:z=f1['y']
   agg.append(np.average(np.abs(z[test]-y2[test]).mean(1),weights=1/np.bincount(g)[g[test]],axis=0))
   pr.append(np.mean((truth(z)!=truth(y2))[test&first]))
  check(model+'_errors',np.mean(agg,0),rb[(rb.subset=='all')&(rb.method==model)][['T','N','P']].values[0])
  check(model+'_decisions',np.mean(pr),ev[(ev.channel=='union')&(ev.subset=='first')&(ev.method==model)&(ev.hour==6)].wrong.iloc[0])
 table('audit',checks,'test count maximum_error')
 print('checked',len(checks),'statistics')
if __name__=='__main__':main()

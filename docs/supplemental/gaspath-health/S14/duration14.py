from common9 import *
from replay8 import blocks,rising,triple
outdir=Path('reports/s14_codex')
T=y[q][:,[0,*range(3,11)]]
absolute=T[:,0:1]+T[:,1:]
def source(kind):
 if kind=='hold':return absolute
 a=[]
 for sd in [42,123,789]:
  p=np.load(Path('runs/s9_codex/three')/f'all_direct_{kind}_{sd}.npz')
  assert np.array_equal(p['idx'],ev)
  z=p['pred'].astype(float);a.append(z[:,:1]+z[:,3:])
 result=absolute.copy();result[ev]-=np.mean(a,0)
 return result
def trailing(v):
 return np.lib.stride_tricks.sliding_window_view(v,12,axis=0).mean(-1)
def center(v):
 c=np.median(v,axis=-1,keepdims=True)
 return np.concatenate([c,v-c],-1)
def count(ix):return 0 if not len(ix) else 1+sum((np.diff(tm[ix])>30)|(np.diff(s[ix])!=0))
def calibrate(v,j):
 budget=int(len(j)*3/1200)
 best=0;limit=np.inf
 for a in np.unique(v[j])[::-1][:5000]:
  n=count(j[v[j]>a])
  if n>budget:break
  if n>best:best=n;limit=a
  if n==budget:break
 assert best>0
 return limit
def adjusted(diff,mu,sig,activity):
 z=center(diff)
 # Dispersion of the other seven probes excludes the tested observation.
 dev=diff-diff.mean(-1,keepdims=True)
 e2=(dev**2).sum(-1,keepdims=True)
 var=np.concatenate([e2/8,np.maximum(0,e2-8*dev**2/7)/7],-1)
 if mode=='condition':var*=0
 if mode=='spatial':activity=1
 return (z-mu)/np.sqrt((sig*activity)**2+var)
out=[];errors=[]
for h in [6,24]:
 gap=h*12
 ids=np.concatenate([seg[gap+13::gap+26] for seg in blocks(te) if len(seg)>gap+13])
 g=s[ids]
 hit=ids[:,None]+np.arange(-2,1)
 late=hit[:,:,None]+np.arange(-11,1)
 early=late-gap
 assert np.all(s[early]==g[:,None,None]) and np.all(tm[late]-tm[early]==5*gap)
 valid=age>=gap+11
 w=x[q,1:3]
 for mode in ['condition','combined']:
  ref=pd.read_csv(outdir/(mode+'_slow_probes.csv'))
  cuts=pd.read_csv(outdir/(mode+'_continuous.csv'))
  ranks={}
  for key in ['pre','shortOnly','raw','hold']:
   a=source(key)
   num=np.arange(n)[valid]
   starts=num[:,None]+np.arange(-11,1)
   R=a[starts].mean(1)-a[starts-gap].mean(1)
   u=center(R[cal[num]])
   mu=np.median(u,0);sig=1.4826*np.median(abs(u-mu),0)
   cut=cuts[(cuts.hours==h)&(cuts.model==key)].threshold.item()
   change=w[late].mean(2)-w[early].mean(2)
   alpha=np.sqrt(1+(change[:,:,0]/300)**2+(change[:,:,1]/5)**2+(w[late,0].std(2)/150)**2+(w[early,0].std(2)/150)**2)
   def score(diff):
    e=center(diff)
    p=np.stack([diff.var(-1)]+[np.delete(diff,k,axis=2).var(-1) for k in range(8)],2)
    if mode=='condition':p[:]=0
    z=(e-mu)/np.sqrt((alpha[:,:,None]*sig)**2+p)
    return (z>cut).all(1).astype(int)-(z< -cut).all(1).astype(int)
   bg=(score(a[late].mean(2)-a[early].mean(2))!=0).any(1)
   for ch in range(9):
    for amp in [2,-2]:
     for prior in [0,.5,1.]:
      delta=(np.ones(8) if ch==0 else np.eye(8)[ch-1])*amp
      v=a[late]+(prior+(1-prior)*(late-ids[:,None,None]+gap)/gap)[...,None]*delta
      baseline=a[early]+prior*delta
      sign=score(v.mean(2)-baseline.mean(2))
      ok=(~bg)&(sign[:,ch]==np.sign(amp))&((sign!=0).sum(1)==1)
      rr=pd.Series(ok).groupby(g).mean().values
      row=ref[(ref.hours==h)&(ref.model==key)&(ref.probe==ch)&(ref.amp==amp)&(ref.prior==prior)]
      assert ok.sum()==row.correct.item()
      errors.append(abs(rr.mean()-row.rate.item()))
      if prior==0:ranks.setdefault((key,'one' if ch else 'common'),[]).append(rr)
  for kind in ['one','common']:
   for refkey in ['shortOnly','raw','hold']:
    d=np.mean(ranks['pre',kind],0)-np.mean(ranks[refkey,kind],0)
    out.append([h,mode,kind,refkey,len(d),d.mean(),*np.quantile(np.random.default_rng(42).choice(d,(5000,len(d))).mean(1),[.025,.975])])
print(len(errors),max(errors))
assert max(errors)<1e-7
p=pd.DataFrame(out,columns='hours mode kind ref runs delta low high'.split())
p.to_csv(outdir/'duration_pairs.csv',index=False,float_format='%.8f')
print(p.query("hours==24").round(4).to_string(index=False))

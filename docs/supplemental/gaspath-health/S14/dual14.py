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
 var[...,0]=0
 activity=np.broadcast_to(activity,z.shape).copy()
 activity[...,1:]=1
 if mode=='spatial':activity=1
 return (z-mu)/np.sqrt((sig*activity)**2+var)
mode='dual'
pair={};intervals=[]
rows=[];summary=[];probes=[]
for hours in [6,24]:
 gap=12*hours
 # Window boundaries include one hour before ramp, one after and 2 points for confirmation.
 valid=age>=gap+13
 ids=np.concatenate([v0[gap+13::gap+26] for v0 in blocks(te) if len(v0)>gap+13])
 assert valid[ids].all() and (s[ids]==s[ids-gap-13]).all()
 group=s[ids]
 u=x[q,1:3]
 vals=np.zeros_like(u);vals[11:]=trailing(u)
 z=vals-vals[np.maximum(0,I-gap)]
 sd=np.zeros(n);sd[11:]=np.lib.stride_tricks.sliding_window_view(u[:,0],12).std(1)
 activity=np.sqrt(1+(z[:,0]/300)**2+(z[:,1]/5)**2+(sd/150)**2+(sd[np.maximum(0,I-gap)]/150)**2)[:,None]
 for kind in ['hold','shortOnly','raw','pre','meanPre','meanShort']:
  if kind.startswith('mean'):
   signal=source('pre' if kind=='meanPre' else 'shortOnly')
   a=absolute+(signal-absolute).mean(1,keepdims=True)
  else:a=source(kind)
  smooth=np.zeros_like(a);smooth[11:]=trailing(a)
  d=smooth-smooth[np.maximum(0,I-gap)]
  e=center(d)
  first_ok=(age>=gap+11)
  z=e[cal&first_ok];mu=np.median(z,0);sig=1.4826*np.median(abs(z-mu),0)
  assert (sig>0).all()
  confirm=triple(adjusted(d,mu,sig,activity))
  j=I[cal&valid];jj=I[te&valid]
  aa=abs(confirm[j])
  weight=np.array([np.quantile(aa[:,0],.99)]+[np.quantile(aa[:,1:].max(1),.99)]*8)
  val=(abs(confirm)/weight).max(1)
  cut=calibrate(val,j)
  cnt=[count(ix[val[ix]>cut]) for ix in [j,jj]]
  rates=[c*1200/len(k) for c,k in zip(cnt,[j,jj])]
  assert rates[0]<=3.00001
  assert sum(rising(val[seg[valid[seg]]]>cut).sum() for seg in blocks(te) if valid[seg].any())==cnt[1]
  background=val[ids]>cut
  summary.append([hours,kind,len(j)/12,len(jj)/12,*cnt,*rates,len(ids),len(set(group)),background.sum(),cut])
  # Non-overlapping endpoint test. First reference mean covers offsets -13..-2 from onset.
  ix=ids[:,None]+np.arange(-2,1)
  for ch in range(9):
   v=np.ones(8) if not ch else np.eye(8)[ch-1]
   for amp in [2,-2,4,-4]:
    for prior in [0,.5,1.]:
     def shift(offset):
      times=offset[:,None]+np.arange(-11,1)
      return amp*(prior+(1-prior)*np.clip(times/gap,0,1)).mean(1)
     factor=shift(np.arange(-2,1)+gap)-shift(np.arange(-2,1))
     raw=d[ix]+factor[None,:,None]*v
     if prior==1:assert np.array_equal(raw,d[ix])
     scores=adjusted(raw,mu,sig,activity[ix])/weight
     # Direct check from original absolute measurements and an independently formed time profile.
     if amp==2 and ch in (0,4) and prior==0:
      sample=ix[:,:,None]+np.arange(-11,1)
      perturb=amp*np.clip((sample-ids[:,None,None]+gap)/gap,0,1)
      delta=(a[sample]+perturb[...,None]*v).mean(2)-a[sample-gap].mean(2)
      assert np.allclose(delta,raw,atol=1e-8)
      for q0 in range(8):
       zz=np.delete(delta,q0,axis=2)
       test=(delta[:,:,q0]-np.median(delta,axis=2)-mu[1+q0])/np.sqrt(sig[1+q0]**2+zz.var(2))/weight[1+q0]
       assert np.max(abs(test-scores[:,:,1+q0]))<1e-6
     signed=(scores>cut).all(1).astype(int)-(scores< -cut).all(1).astype(int)
     correct=(~background)&(signed[:,ch]==np.sign(amp))&((signed!=0).sum(1)==1)
     if prior==1:assert not correct.any()
     rates0=by(correct.astype(float),group)
     pair.setdefault((hours,kind,'common' if ch==0 else 'one',abs(amp),prior),[]).append(rates0)
     probes.append([hours,kind,ch,amp,prior,len(ids),len(set(group)),correct.sum(),rates0.mean()])
     rows.append([hours,kind,'common' if ch==0 else 'one',abs(amp),prior,rates0.mean()])
print(pd.DataFrame(summary).round(3).to_string(index=False))
pd.DataFrame(summary,columns='hours model calibration_hours test_hours cal_events events cal100 test100 trials runs background threshold'.split()).to_csv(outdir/(mode+'_continuous.csv'),index=False,float_format='%.8f')
pd.DataFrame(probes,columns='hours model probe amp prior trials groups correct rate'.split()).to_csv(outdir/(mode+'_slow_probes.csv'),index=False,float_format='%.8f')
p=pd.DataFrame(rows,columns='hours model kind amplitude prior rate'.split()).groupby(['hours','model','kind','amplitude','prior'],as_index=False).rate.mean()
p.to_csv(outdir/(mode+'_slow.csv'),index=False,float_format='%.8f')
print(p.query("amplitude==2 and prior<1").pivot(index=['hours','model'],columns=['kind','prior'],values='rate').round(4).to_string())
print('COMPLETE')

for (h,k,z,a,p),v in pair.items():
 for ref in ['shortOnly','meanShort','hold']:
  d=np.mean(v,0)-np.mean(pair[h,ref,z,a,p],0)
  intervals.append([h,k,z,a,p,ref,len(d),d.mean(),*np.quantile(np.random.default_rng(42).choice(d,(5000,len(d))).mean(1),[.025,.975])])
pd.DataFrame(intervals,columns='hours model kind amp prior ref runs delta low high'.split()).to_csv(outdir/'slow_pairs.csv',index=False,float_format='%.8f')
print('VERIFIED')

from base20 import *
def verify():
 lock=guard('audit')
 a,h,T=load()
 ix=np.load(R/'stable.npz')['ids']
 raw=np.load('runs/sec_v5/base.npz');q=raw['q'];s=raw['s']
 x=raw['x'];y=raw['y'];w=q[ix,None]+np.arange(-29,1)
 assert np.array_equal(a[:,0],s[ix]) and np.all(a[1:,4]-a[:-1,4]>=65)
 assert np.max(abs((y[w,3:]+y[w,:1]).mean(1)-T))<1e-8
 # Independently enumerate admission and nearest historical windows for a stratified sample.
 top=np.load(R/'top5_1.npz')
 keep=(top['r']>=0).sum(1)>=3
 j=top['j'][keep];r=top['r'][keep]
 selected=np.load(R/'selected.npz')
 probe=np.unique(np.linspace(0,len(j)-1,177).astype(int))
 z=h[:,-30:].mean(1);cnt=0;bad=0;hi=0
 for n in probe:
  t=j[n];d=abs(z-z[t])/limits
  valid=(a[:,2]<a[t,1])&(a[:,0]!=a[t,0])&(d<=1).all(1)
  dist=(d**2).sum(1)
  ref=[]
  for g in np.unique(a[valid,0]):
   ix0=np.flatnonzero(valid&(a[:,0]==g))
   ref.append(ix0[dist[ix0].argmin()])
  ref=np.array(ref)[np.argsort(dist[ref],kind='stable')]
  assert np.array_equal(ref,r[n,:len(ref)]) and (r[n,len(ref):]==-1).all()
  for c in range(8):
   idx=np.arange(8)!=c;v=T[ref][:,idx]-T[t,idx]
   sq=np.sum((v-v.mean(1,keepdims=True))**2,1)
   scores=np.arange(len(ref))+sq.argsort(kind='stable').argsort(kind='stable')
   truth=ref[np.argsort(scores,kind='stable')[:3]]
   assert np.array_equal(truth,selected['physical_peer'][n,c+1])
   cnt+=1
 # Use the actual S17 saved predictions, independent of S18 caches.
 tev=np.load('runs/sec_v5/selected.npz')['cuts']
 ev=np.flatnonzero(raw['first']>=tev[1])
 models=[]
 for seed in [42,123,789]:
  p=np.load('runs/s17_codex/pre_%d_robust.npz'%seed)
  assert np.array_equal(p['idx'],ev)
  models.append(p['pred'][:,0])
 mapped=np.full(len(s),np.nan);mapped[ev]=np.mean(models,0)
 w=np.load(R/'week.npz');jj=w['j'];idx=w['idx'];sp=w['sparse']
 assert np.array_equal(jj,idx[:,1])
 assert np.all((np.diff(a[jj[sp],4])>=180*60)|(np.diff(a[jj[sp],0])!=0))
 correction=mapped[ix[:,None]+np.arange(-5,1)].mean(1)
 # Independent linear estimate through an augmented least-squares system.
 tr=a[:,3]==0;z=z[:,:3];z=(z-z[tr].mean(0))/z[tr].std(0)
 F=np.c_[z,T.mean(1)];U=[]
 for g in np.unique(a[tr,0]):
  v=F[a[:,0]==g]
  if len(v)>1:U.append((v-v.mean(0))/np.sqrt(len(v)))
 V=np.vstack(U);lin=z@np.linalg.lstsq(np.vstack([V[:,:3],np.eye(3)*np.sqrt(.001)]),np.r_[V[:,3],[0]*3],rcond=None)[0]
 cal=a[jj,3]==1;te=~cal
 out=[];audit=[];stat=[]
 table=pd.read_csv(D/'week.csv')
 for k,y0 in [('pre',correction),('linear',lin)]:
  scores=[];signals=[]
  for t in jj:
   ids=np.flatnonzero((a[:,0]==a[t,0])&(a[:,4]<=a[t,4]))
   times=a[t,4]-a[ids,4];near=ids[times<=720];far=ids[(times>=7200)&(times<=10080)]
   assert len(near)>=4 and len(far)>=8
   val=T[near].mean(0)-T[far].mean(0)
   scores.append(np.median(val)-(y0[near].mean()-y0[far].mean()))
   def gain(pts):
    elapsed=a[pts,4,None]-a[t,4]+np.arange(-29,1)
    return np.maximum(0,elapsed+10080).mean()/10080
   signals.append(2*(gain(near)-gain(far)))
  scores=np.array(scores);assert np.isfinite(scores).all()
  signals=np.array(signals)
  for budget in [.01,.025,.05,.075,.1]:
   cut=np.sort(abs(scores[cal]))[int(np.ceil((1-budget)*(cal.sum()-1)))]
   alarm=abs(scores)>cut
   hit=np.mean([(~alarm)&(sign*scores+signals>cut) for sign in (-1,1)],0)
   for label,idx0 in [('all',np.flatnonzero(te)),('separated',sp)]:
    g=a[jj[idx0],0];rate=by(hit[idx0],g).mean()
    out.append([k,budget,label,len(g),len(set(g)),cut,by(alarm[idx0],g).mean(),rate])
    if budget==.05:
     row=table.query("method==@k and rule=='average' and hours==168 and amplitude==2 and sample==@label").iloc[0]
     delta=abs(rate-row.success);audit.append([k,label,len(g),delta,cnt]);assert delta<1e-7
  for c in np.unique(a[jj[cal],0]):
   cut=np.quantile(abs(scores[cal&(a[jj,0]!=c)]),.95,method='higher')
   alarm=abs(scores)>cut;hit=np.mean([(~alarm)&(sign*scores+signals>cut) for sign in (-1,1)],0)
   g=a[jj[te],0];stat.append([k,cut,by(alarm[te],g).mean(),by(hit[te],g).mean()])
 write('budget',out,'model budget sample windows segments threshold background success')
 write('audit',audit,'model sample windows rate_difference spatial_checks')
 u=pd.DataFrame(stat,columns='model threshold background success'.split()).groupby('model').agg(['min','max'])
 u.columns=['_'.join(v) for v in u.columns];u.to_csv(D/'omit.csv',float_format='%.8f')
 print('COMPLETE',cnt)
if __name__=='__main__':verify()

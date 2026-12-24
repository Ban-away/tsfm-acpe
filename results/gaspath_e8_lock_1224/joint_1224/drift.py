from measures import *
trace=[];null=[];pairs=[];R=[];truths=[]
for f in ['DS02','DS04']:
 U=np.load(base/(f+'.npz'))['info'];I=U[:,0]!=0
 u,v,t,d,y,s=data(f)
 lengths={(j,c):n for part,sp,j,c,begin,n,hs,ph,elapsed in json.load(open(base/(f+'.json')))}
 a=np.r_[0,np.flatnonzero((np.diff(U[:,1])!=0)|(np.diff(U[:,2])!=0))+1];b=np.r_[a[1:],len(U)]
 uid=U[a,1];cy=U[a,2];va=U[a,0]==1;tr=U[a,0]==0;te=U[a,0]==2
 count=b-a;deg=U[a,3]==0
 secs=np.zeros(len(U));secs[I]=s
 ends=secs[b-1]+np.array([lengths[j,c]-U[i-1,5]-1 for j,c,i in zip(uid,cy,b)])
 units=np.unique(uid)
 T=np.load(f+'.truth.npy')[a];active=np.ptp(T[tr],0)>0
 for j in np.unique(uid[te]):
  w=(uid==j);h=w&~deg;z=w&deg
  vals=T[w][:,active];n=h.sum()
  truths.append([f,int(j),n,int((ends[z]<=36000).sum()),np.abs(vals[n]-vals[n-1]).mean(),np.median(abs(np.diff(vals[:n],axis=0)).mean(1)),np.percentile(abs(np.diff(vals[:n],axis=0)).mean(1),95)])
 def pool(E):
  scale=np.std(E[U[:,0]==0],axis=0)
  return np.add.reduceat(np.clip(E/np.maximum(scale,1e-10),-4,4),a,axis=0)/count[:,None]
 def path(e):
  r=np.zeros((len(U),5))
  r[U[:,0]==0]=np.load('train_'+f+'.'+e+'.npy')
  r[I]=np.load(f+'.'+e+'.npy')
  return r
 sensor=pool(np.load(f+'.sensor.npz')['e'])
 flights=np.array([lengths[j,c] for j,c in zip(uid,cy)])
 age=np.zeros(len(a))
 for j in units:age[uid==j]=np.cumsum(flights[uid==j])/3600
 def analyze(tag,m):
  # Drop one health training engine at a time only from detector calibration, not from the already trained backbone
  for drop in [0]+list(np.unique(uid[tr])):
   fit=tr&(uid!=drop);ref=(fit|va)&(cy>5)
   time=np.zeros(len(m));z=m.copy()
   for j in units:
    g=uid==j;h=g&(cy<=5)
    time[g]=cy[g]-cy[h].mean()
    z[g]-=m[h].mean(0)
   slope=time[fit]@z[fit]/(time[fit]@time[fit])
   x=(z-z[fit].mean(0))/z[fit].std(0).clip(1e-9)
   cov=np.atleast_2d(np.cov(x[fit].T));inv=np.linalg.inv(.85*cov+.15*np.eye(len(cov)))
   w=slope/z[fit].std(0).clip(1e-9);w=inv@w/np.sqrt(w@inv@w+1e-10)
   score=x@w
   for i in range(1,len(score)):
    if cy[i]>6:score[i]=.4*score[i]+.6*score[i-1]
   st=np.minimum(score,np.roll(score,1));eligible=cy>6
   thr=st[ref&eligible].max()
   on=(st>thr)&eligible;alarm=on&~np.roll(on,1)
   if drop==0:
    for i in np.flatnonzero(te&eligible):
     trace.append([f,tag,int(uid[i]),int(cy[i]),age[i],int(deg[i]),ends[i]/3600 if deg[i] else np.nan,st[i],thr,int(alarm[i])])
     if deg[i] and ends[i]<=36000:
      for j in np.unique(uid[te]):
       h=np.flatnonzero((uid==j)&~deg&eligible&(abs(age-age[i])<=2))
       if not len(h) or j==uid[i]:continue
       n=h[np.argmin(abs(age[h]-age[i]))]
       pairs.append([f,tag,int(uid[i]),int(cy[i]),int(j),int(cy[n]),age[i]-age[n],float(st[i]>st[n])+.5*float(st[i]==st[n])])
    for j in np.unique(uid[te]):
     g=uid==j;post=g&(cy>5)
     v=(x@w)[post]
     rg=np.random.default_rng(42+int(j))
     zz=np.stack([rg.permutation(v) for _ in range(500)])
     for i in range(1,len(v)):zz[:,i]=.4*zz[:,i]+.6*zz[:,i-1]
     ex=(zz[:,1:]>thr)&(zz[:,:-1]>thr)
     clean=(~ex[:,~deg[post][1:]].any(1))&ex[:,(deg[post]&(ends[post]<=36000))[1:]].any(1)
     null.append([f,tag,j,clean.mean()])
   for j in np.unique(uid[te]):
    g=uid==j;h=g&~deg&(cy>5);bad=g&deg
    fp=alarm[h].sum();times=ends[alarm&bad];delay=times.min()/3600 if times.size else np.nan
    R.append([f,tag,int(drop),int(j),thr,int(fp),fp*6000/count[h].sum(),int(delay<=10),int(delay<=20),int(fp==0 and delay<=10),int(fp==0 and delay<=20),int(times.size>0),delay,auc(st[h&eligible],st[bad&(ends<=36000)]),int(on[bad][0] and on[h][-1])])
 analyze('cycle',cy[:,None].astype(float))
 analyze('hours',age[:,None]);analyze('sensor',sensor)
 for k in ['base','q','c','both']:
  e=pool(np.mean([path(k+'_'+str(seed)) for seed in [42,123,789]],0))
  analyze(k,e);analyze(k+'+sensor',np.column_stack([sensor,e]))
  if k=='both':
   for seed in [42,123,789]:
    analyze(k+str(seed)+'+sensor',np.column_stack([sensor,pool(path(k+'_'+str(seed)))]))
df=pd.DataFrame(R,columns='family model drop_id unit threshold alarms fp100 by10 by20 clean10 clean20 hit hours auc10 already_on'.split())
df.to_csv('drift_units.csv',index=False)
m=df.groupby(['family','model','drop_id']).mean(numeric_only=True)
m.to_csv('drift.csv')
print(m.xs(0,level=2)[['alarms','by10','clean10','clean20','hit','auc10']].round(3).to_string())
pd.DataFrame(trace,columns='family model unit cycle age deg hours score threshold alarm'.split()).to_csv('trace.csv',index=False)
pd.DataFrame(null,columns='family model unit shuffled'.split()).to_csv('permutation.csv',index=False)
pd.DataFrame(pairs,columns='family model unit cycle other refcycle age_gap win'.split()).to_csv('match.csv',index=False)
from measures import *
R=[];truths=[]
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
 def analyze(tag,m):
  ref=(tr|va)&(cy>5)
  # Estimate common healthy drift and unit-specific offsets using commissioning flights
  time=np.zeros(len(m));z=m.copy()
  for j in units:
   g=uid==j;h=g&(cy<=5)
   time[g]=cy[g]-cy[h].mean()
   z[g]-=m[h].mean(0)
  slope=time[tr]@z[tr]/(time[tr]@time[tr])
  for adjust in [False,True]:
   q=z-adjust*time[:,None]*slope
   cen=q[tr].mean(0);sd=q[tr].std(0).clip(1e-9)
   x=(q-cen)/sd
   cov=np.atleast_2d(np.cov(x[tr].T));inv=np.linalg.inv(.85*cov+.15*np.eye(len(sd)))
   w=slope/sd;w=inv@w/np.sqrt(w@inv@w+1e-10)
   for alpha in [1.,.4]:
    sm=x.copy()
    for i in range(1,len(sm)):
     if cy[i]>6:sm[i]=alpha*x[i]+(1-alpha)*sm[i-1]
    for rule,score in [('cov',np.sqrt(((sm@inv)*sm).sum(1))),('max',abs(sm).max(1)),('drift',sm@w)]:
     for policy in ['single','pair']:
      eligible=cy>5 if policy=='single' else cy>6
      st=score if policy=='single' else np.minimum(score,np.roll(score,1))
      thr=st[ref&eligible].max()
      on=(st>thr)&eligible;alarm=on&~np.roll(on,1)
      for j in np.unique(uid[te]):
       g=uid==j;h=g&~deg&(cy>5);z1=g&deg
       fp=alarm[h].sum()
       times=ends[alarm&z1];delay=times.min()/3600 if times.size else np.nan
       R.append([f,tag,adjust,alpha,rule,policy,int(j),thr,int(fp),fp*6000/count[h].sum(),int(delay<=10),int(delay<=20),int(fp==0 and delay<=10),int(fp==0 and delay<=20),int(times.size>0),delay,auc(st[h&eligible],st[z1&(ends<=36000)])])
 for k in ['env','sensor']:
  e=np.load(f+'.'+k+'.npz')['e']
  analyze(k,pool(e))
  if k=='sensor':
   analyze('fan',pool(e[:,[4,5,6]]))
   analyze('turbine',pool(e[:,[2,3,8,9]]))
 analyze('oracle',T[:,active])
pd.DataFrame(truths,columns='family unit healthy_cycles flights10 jump median_healthy p95_healthy'.split()).to_csv('transition.csv',index=False)
df=pd.DataFrame(R,columns='family model adjust alpha rule policy unit threshold alarms fp100 by10 by20 clean10 clean20 hit hours auc10'.split())
df.to_csv('trend_units.csv',index=False)
df.groupby(['family','model','adjust','alpha','rule','policy']).mean(numeric_only=True).to_csv('trend.csv')
print(len(df))
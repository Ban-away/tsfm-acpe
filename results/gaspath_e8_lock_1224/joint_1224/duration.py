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
   period=np.median(flights[fit]);periods=flights/period
   for i in range(1,len(score)):
    if cy[i]>6:
     a1=.6**periods[i]
     score[i]=(1-a1)*score[i]+a1*score[i-1]
   st=np.minimum(score,np.roll(score,1));eligible=cy>6
   thr=st[ref&eligible].max()
   on=(st>thr)&eligible;alarm=on&~np.roll(on,1)

   for j in np.unique(uid[te]):
    g=uid==j;h=g&~deg&(cy>5);bad=g&deg
    fp=alarm[h].sum();times=ends[alarm&bad];delay=times.min()/3600 if times.size else np.nan
    R.append([f,tag,int(drop),int(j),thr,int(fp),fp*6000/count[h].sum(),int(delay<=10),int(delay<=20),int(fp==0 and delay<=10),int(fp==0 and delay<=20),int(times.size>0),delay])
 analyze('sensor',sensor)
 analyze('hours',age[:,None])
 analyze('both',pool(np.mean([path('both_'+str(seed)) for seed in [42,123,789]],0)))
df=pd.DataFrame(R,columns='family model drop_id unit threshold alarms fp100 by10 by20 clean10 clean20 hit hours'.split())
df.to_csv('duration.csv',index=False)
print(df.query('drop_id==0').groupby(['family','model'])[['alarms','by10','clean10','hit']].sum())
print(df.query('drop_id==0 and model=="sensor"').to_string(index=False))
from measures import *
trace=pd.read_csv('trace.csv')
rows=[]
for f in families[:2]:
 parts=data(f);u,v,t,d,y,s=parts
 sc=[]
 for seed in [42,123,789]:
  e=np.load(f+'.both_'+str(seed)+'.npy')
  z=abs(robust(e,v)).max(1)
  sc.append(z>np.quantile(z[v],.99,method='higher'))
 votes=np.sum(sc,0)>=2
 for j,g,q,a,dy,early,ts in windows(*parts):
  post=q[:,2]>5;h=(~a)&post
  neural=trigger(votes[g].astype(float),q,.5)&post
  for aux in ['sensor','hours','cycle']:
   z=trace[(trace.family==f)&(trace.unit==j)&(trace.model==aux)&(trace.alarm==1)]
   # flight decision at actual flight end. Merge same-flight notifications, retaining first timestamp.
   for policy in ['aux','vote','either']:
    if policy=='vote' and aux!='sensor':continue
    alerts={}
    if policy!='vote':
     for r in z.itertuples():alerts[int(r.cycle)]=r.hours if r.deg else -1
    if policy!='aux':
     for i in np.flatnonzero(neural):
      c=int(q[i,2]);alerts[c]=min(alerts.get(c,np.inf),ts[i]/3600 if a[i] else -1)
    fp=sum(w<0 for w in alerts.values());at=min([w for w in alerts.values() if w>=0],default=np.inf)
    rows.append([f,j,policy if policy=='vote' else aux+'-'+policy,fp,fp*6000/h.sum(),int(at<=10),int(at<=20),int(fp==0 and at<=10),int(fp==0 and at<=20),int(np.isfinite(at)),at])
z=pd.DataFrame(rows,columns='family unit method false_flights fp100 by10 by20 clean10 clean20 hit delay'.split())
z.to_csv('combination.csv',index=False)
print(z.groupby(['family','method'])[['false_flights','by10','clean10','clean20','hit']].sum().to_string())
print(z[z.method=='sensor-either'].round(3).to_string(index=False))
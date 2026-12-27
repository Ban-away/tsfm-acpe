from base18 import *
def run():
 lock=guard('match')
 with np.load(R/'focused_seconds.npz') as data:j0=int(data['anchor'])
 mask0=pd.read_pickle('runs/sec_v4/minmask.pkl')
 run=mask0.segment.values;usable=mask0.usable.values
 def avg(a):return np.lib.stride_tricks.sliding_window_view(a,5,axis=0).mean(-1)
 vec=np.c_[x,y[:,:3],aux[:,:2]]
 # Non-overlapping candidates: one representative per cluster of command changes.
 raw=np.flatnonzero((np.diff(x[:,0])< -1)&np.isfinite(np.diff(x[:,0])))+1
 raw=raw[(raw>=10)&(raw+12<len(x))]
 raw=raw[np.r_[True,np.diff(raw)>2]]
 def valid(j):
  return (run[j-10]==run[j+12])&usable[j-10]&usable[j+12]&(run[j]!=run[j0])&np.isfinite(vec[j]).all(1)
 cand=raw[valid(raw)]
 cmd=x[:,0]
 mask=(np.ptp(cmd[cand[:,None]+np.arange(-6,0)],1)<1)&(np.ptp(cmd[cand[:,None]+np.arange(2,12)],1)<1)
 cand=cand[mask];d=cmd[cand+2]-cmd[cand-1]
 cand=cand[(d<=-45)&(d>=-55)]
 def agg(j):
  a=np.median(vec[j[:,None]+np.arange(-5,0)],1)
  b=np.median(vec[j[:,None]+np.arange(5)],1)
  return b-a
 # Locate the preceding change on the minute grid.
 k=np.arange(j0-8,j0-3);event=k[np.argmin(np.diff(cmd)[k-1])]
 assert abs(cmd[event+2]-cmd[event-1]+50)<2 and abs(j0-event)<=7
 delay=j0-event
 # Merge candidates whose windows would overlap; kept in time order.
 keep=[]
 for j in cand:
  if not keep or j-keep[-1]>=23:keep.append(j)
 cand=np.array(keep,dtype=int)
 ref=np.array([j0]);target=agg(ref)[0];out=[]
 for name,m in [('all',np.ones(len(cand),bool)),('power',abs(cmd[cand+2]-cmd[event+2])<=500),('similar',(abs(cmd[cand+2]-cmd[event+2])<=500)&(abs(x[cand,2]-x[event,2])<=3)&(abs(x[cand,3]-x[event,3])<=.5))]:
  j=cand[m]+delay;u=agg(j)
  ok=np.isfinite(u).all(1);j=j[ok];u=u[ok]
  out.append([name,len(j),len(set(run[j])),np.sum(u[:,4]<-10),np.sum(u[:,4]<=target[4]),np.sum((u[:,5]<-40)&(u[:,6]<-15)&(u[:,8]>.5)),*(np.median(u,0) if len(j) else [None]*9)])
 out.append(['focus',1,1,int(target[4]<-10),1,int((target[5]<-40)&(target[6]<-15)&(target[8]>.5)),*target])
 df=pd.DataFrame(out,columns='group windows segments down10 down_focus mechanical command power inlet proxy temp speed pressure fuel vane'.split())
 df.to_csv(D/'command.csv',index=False,float_format='%.8f')
 # Independent scan of ten-minute plateaus at fixed command, merging correlated extremes.
 i=np.arange(6,len(run)-6);i=i[(run[i-5]==run[i+4])&usable[i-5]&usable[i+4]&(run[i]!=run[j0])]
 i=i[np.ptp(cmd[i[:,None]+np.arange(-5,5)],1)<1]
 r=[]
 for sub in np.array_split(i,24):
  diff=agg(sub)
  ok=(abs(diff[:,1])<50)&(abs(diff[:,2])<1)&(abs(diff[:,3])<.5)&np.isfinite(diff).all(1)
  r.append(np.c_[sub[ok],diff[ok]])
 r=np.vstack(r);j=r[:,0].astype(int);u=r[:,1:]
 rows=[]
 for name,m in [('all',np.ones(len(j),bool)),('power',abs(cmd[j]-cmd[j0])<=500),('similar',(abs(cmd[j]-cmd[j0])<=500)&(abs(x[j,2]-x[j0,2])<=3)&(abs(x[j,3]-x[j0,3])<=.5))]:
  for label,flag in [('eligible',m),('down10',m&(u[:,4]<-10)),('down15',m&(u[:,4]<-15)),('matched_pattern',m&(u[:,4]<-15)&(u[:,5]<-40)&(u[:,6]<-15)&(u[:,8]>.5))]:
   idx=j[flag];nblocks=int(len(idx)>0)+np.sum((np.diff(idx)>10)|(np.diff(run[idx])!=0))
   rows.append([name,label,len(idx),len(set(run[idx])),nblocks])
 save('plateau_scan',rows,'range criterion candidate_minutes segments clusters')
 print('COMPLETE')
if __name__=='__main__':run()

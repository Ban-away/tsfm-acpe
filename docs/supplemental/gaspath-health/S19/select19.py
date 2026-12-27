from extract19 import *
def select():
 f=(R/'cohort.lock').open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 t,g,p,it=plan()
 with np.load(R/'seconds.npz') as z:
  assert np.array_equal(it,z['intervals']) and np.array_equal(z['cols'],cols)
  v=z['v'];tt=z['tm']
 v[:,3]*=1000
 old=pd.read_csv('runs/sec_v3/steps.csv',parse_dates=['time'])
 prior=(old.time-pd.Timedelta(hours=8)).values.astype('datetime64[s]').astype('int64')
 assert (np.diff(tt)>0).all()
 cmd=v[:,0];changes=np.flatnonzero((abs(np.diff(cmd))>1)&(np.diff(tt)==1))+1
 chosen=[];st=[]
 for ev0 in np.split(changes,np.where(np.diff(tt[changes])>2)[0]+1):
  j=ev0[0];b=ev0[-1]
  if b-j>2 or j<64 or j+32>=len(v) or tt[j+32]-tt[j-64]!=96:continue
  if not (np.ptp(cmd[j-64:j])<.1 and np.ptp(cmd[b:j+33])<.1):continue
  delta=cmd[b]-cmd[j-1]
  if not 60<=abs(delta)<=600:continue
  k=np.searchsorted(t,tt[j]//60*60)
  if t[k]!=tt[j]//60*60 or p[k]<0:continue
  end=min(len(v),j+97)
  if tt[j-64]<t[0] or tt[end-1]>=t[-1]+60:continue
  m=np.searchsorted(t,tt[j-64:end]//60*60)
  valid=(t[m]==tt[j-64:end]//60*60)&(p[m]==p[k])&(g[m]==g[k])&(tt[j-64:end]==tt[j]+np.arange(-64,end-j))
  w=v[j-64:end]
  valid&=np.isfinite(w).all(1)&(w[:,1]>=1200)&(w[:,2]>10000)&(w[:,9]>7000)
  valid[b-j+64:]&=abs(w[b-j+64:,0]-cmd[b])<.1
  dur=np.flatnonzero(np.r_[~valid,True])[0]-65
  if dur<32:continue
  chosen.append([tt[j],g[k],p[k],delta,dur,int(np.min(abs(prior-tt[j]))<=2)])
  z=np.full((161,v.shape[1]),np.nan);z[:dur+65]=w[:dur+65];st.append(z)
 a=np.array(chosen);v=np.stack(st)
 assert (np.diff(a[:,0])>0).all()
 rows=[]
 for L in [32,96]:
  keep=np.zeros(len(a),bool);last=-np.inf
  for i,t0 in enumerate(a[:,0]):
   if a[i,4]>=L and t0-64>last:keep[i]=True;last=t0+L
  for h in range(3):
   ii=keep&(a[:,2]==h);cnt=a[ii]
   rows.append([L,h,len(cnt),len(set(cnt[:,1])),sum(cnt[:,3]>0),sum(cnt[:,3]<0),sum(cnt[:,5]),sum((a[:,2]==h)&(a[:,4]>=L))])
   assert np.isfinite(v[ii,:65+L]).all()
  assert (np.diff(a[keep,0])>L+64).all()
  for h in range(2):
   assert a[keep&(a[:,2]==h),0].max()+L<a[keep&(a[:,2]==h+1),0].min()-64
  dump(R/f'set{L}.npz',v=v[keep,:65+L],a=a[keep],cols=cols)
 out=pd.DataFrame(rows,columns='endpoint partition events segments up down prior eligible'.split());print(out.to_string(index=False))
 out.to_csv(D/'counts.csv',index=False)
 print('COMPLETE')
if __name__=='__main__':select()

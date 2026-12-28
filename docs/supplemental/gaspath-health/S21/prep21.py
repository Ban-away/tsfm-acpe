from common9 import *
from base21 import *
def main():
 lock=guard('prep')
 # Allow at least 48 reference samples and at least two subsequent scores.
 use=I[age%6==5]
 g,n=np.unique(s[use],return_counts=True)
 use=use[np.isin(s[use],g[n>=50])]
 grp=s[use];step=age[use]//6;period=cal[use].astype(int)+2*te[use]
 assert np.all((step[1:]==0)|((np.diff(tm[use])==30)&(np.diff(grp)==0)))
 assert np.all(np.diff(q[use])>=30)
 w=q[use,None]+np.arange(-29,1)
 h=x[q[use,None]+np.arange(-63,1),1:]
 temp=(y[w,:1]+y[w,3:]).mean(1)
 Y=temp.mean(1)
 Z=x[w,1:].mean(1)
 assert np.isfinite(np.c_[temp,Z]).all() and np.isfinite(h).all()
 m=pd.read_pickle('runs/sec_v4/minmask.pkl')
 assert (m.segment.values[w]==grp[:,None]).all()
 focus=m.segment.values[int(np.load('runs/s18_codex/focused_seconds.npz')['anchor'])]
 tr=period==0
 for i in [0,1]:
  assert tm[use[period==i]].max()<tm[use[period==i+1]].min()-64
 z=(Z-Z[tr].mean(0))/Z[tr].std(0)
 v=np.c_[z,Y];A=[]
 for k in np.unique(grp[tr]):
  t=v[grp==k];A.append((t-t.mean(0))/np.sqrt(len(t)))
 U=np.vstack(A);B=np.linalg.solve(U[:,:3].T@U[:,:3]+np.eye(3)*.001,U[:,:3].T@U[:,3])
 r=Y-z@B;err=center(r,step)
 # Physical distance and recent change use only available driver variables.
 dist=Z/np.array([200,2,.5])
 features=np.c_[z,h[:,-1]-Z,h[:,-1]-h[:,-6],h[:,-1]-h[:,-31],np.ptp(h,1)]
 features=np.clip((features-features[tr].mean(0))/np.maximum(features[tr].std(0),1e-6),-6,6)
 move=np.ptp(h[:,-30:,0],axis=1)>=50
 aux0=y[w,1:3].mean(1)
 rows=[]
 for p in [0,1,2]:
  for n0 in [0,48,96,192,384,528]:
   i=(period==p)&(step>=n0)
   rows.append([p,n0/2,i.sum(),len(set(grp[i])),move[i].sum(),len(set(grp[i&move])),np.sum(i&(grp==focus))])
 write('coverage',rows,'period minimum_hours endpoints segments moving moving_segments case_endpoints')
 cache('base',ids=use,grp=grp,step=step,period=period,h=h,temp=temp,Y=Y,Z=Z,z=z,dist=dist,features=features,move=move,case=grp==focus,B=B,r=r,err=err,aux=aux0)
 print('COMPLETE',len(Y),len(set(grp)))
if __name__=='__main__':main()

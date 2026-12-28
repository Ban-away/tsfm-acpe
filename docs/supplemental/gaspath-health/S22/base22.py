from data10 import raw,tb,view,meanby,atomic,Path,np,pd,sys,hashlib,fcntl
D=Path('reports/s22_codex'); R=Path('runs/s22_codex')
def lock(k):
 fd=(R/(k+'.lock')).open('a');fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);return fd
def write(name,rows,cols):
 df=pd.DataFrame(rows,columns=cols.split())
 assert df.notna().all().all(),name
 df.to_csv(D/(name+'.csv'),index=False,float_format='%.8f')
def smooth(x,tau):
 a=np.exp(-1/tau);v=x.copy()
 for j in range(1,len(x[0])):v[:,j]=a*v[:,j-1]+(1-a)*x[:,j]
 return v
def channels(w):
 y=w[:,:,-8:];u=y.mean(2)
 speed=w[:,:,4]/np.sqrt((w[:,:,6]+273.15)/288.15)
 return np.concatenate([np.stack([speed,w[:,:,5]*1000,u],2),y-u[:,:,None]],2)
def thin(h):
 ids,_,_,_,_=view(h)
 t=tb.time.values[ids].astype('datetime64[s]').astype(int)
 keep=[];last=-np.inf
 for j,u in enumerate(t):
  if u-last>=64+h:keep.append(ids[j]);last=u
 return np.array(keep)
def get(h):
 ids=thin(h);w=raw[ids,192:256+h]
 assert np.isfinite(w).all() and np.allclose(w[:,:,9],w[:,:,-8:].mean(2))
 z=channels(w);z-=z[:,56:64].mean(1,keepdims=True)
 y=z[:,64:].reshape(len(z),-1,16,11).mean(2)
 g=tb.seg.values[ids];year=tb.time.dt.year.values[ids]
 f=np.where(year<2023,0,np.where(year==2023,1,2))
 assert len(set(g))==sum(len(set(g[f==s])) for s in range(3))
 return ids,w,z,y,g,f
def diagnose():
 support=[];times=[];space=[];pairs=[];profiles=[]
 for h in (32,96):
  ids,w,z,y,g,f=get(h);amp=tb.step.values[ids]
  for fold,label in enumerate(['fit','cal','late']):
   a=f==fold
   support.append([h,label,a.sum(),len(set(g[a])),sum(a&(amp>0)),sum(a&(amp<0))])
   u=y[a,:,3:];c=y[a,:,2:3]
   frac=(c**2).mean((1,2))/((c+u)**2).mean((1,2))
   # Fit associations of contrasts, never infer geometric neighbors.
   corr=np.corrcoef(u.reshape(-1,8).T)
   for i in range(8):
    for j in range(i):pairs.append([h,label,i+1,j+1,corr[i,j]])
   space.append([h,label,np.median(frac),np.median(abs(u)),np.quantile(abs(u),.95),np.median(np.ptp(u,axis=2)),np.mean(np.sum(np.sign(c+u)==np.sign(c),2)>=6)])
   for i in range(8):profiles.append([h,label,i+1,np.median(abs(u[:,:,i])),np.quantile(abs(u[:,:,i]),.95)])
   for direction,flag in [('all',a),('rise',a&(amp>0)),('fall',a&(amp<0))]:
    b=z[flag,64:,:3]/amp[flag,None,None]*200;s=g[flag]
    for span in ([32,96] if h==96 else [32]):
     curve=np.stack([np.median(b[s==k,:span],0) for k in np.unique(s)])
     end=np.median(curve[:,-5:],1);ok=(end>0).all(1)
     for ratio in (.25,.5,.75):
      v=curve[ok]>=end[ok,None,:]*ratio
      cross=v[:,:-2]&v[:,1:-1]&v[:,2:]
      hit=cross.any(1).all(1);t=cross[hit].argmax(1)
      if len(t):times.append([h,span,label,direction,ratio,len(curve),len(t),*np.median(t,0),np.median(t[:,2]-t[:,0]),sum(t[:,2]>t[:,0])])
 write('support',support,'h period events segments up down')
 write('phase',times,'h span period direction ratio segments retained shaft pressure temp paired_lag later')
 write('spatial',space,'h period median_common_share median_local p95_local median_range six_agree')
 write('correlation',pairs,'h period i j correlation')
 write('probe',profiles,'h period probe median_local p95_local')
if __name__=='__main__':diagnose()

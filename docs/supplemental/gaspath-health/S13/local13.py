from range13 import *
A=np.load(R/'confirm.npz')
V=np.vstack([w,A['w']]);G=np.r_[g,A['g']]
F=np.r_[a['fold'],np.repeat(3,len(A['w']))]
S=phase(inputs(V[:,:128]))[:,-1]
T=V[:,:,10:];B=T[:,120:128].mean(1,keepdims=True)
Y=agg(T[:,128:]-B);X=cond(V)
def regress(z,b,alpha=.01):
 # Fixed fit only. Adding further records does not enter the estimator.
 m=z[F==0].reshape(-1,z.shape[-1]);u=(z-m.mean(0))/m.std(0).clip(1e-6)
 u=u.clip(-8,8)/np.sqrt(u.shape[-1])
 u=np.concatenate([np.ones_like(u[:,:,:1]),u],2)
 v=u[F==0].reshape(-1,u.shape[-1])
 h=v.T*np.repeat(weights(G[F==0])/z.shape[1],z.shape[1])
 coeff=np.linalg.solve(h@v+alpha*np.eye(h.shape[0]),h@b[F==0].reshape(len(v),-1))
 return (u@coeff).reshape(b.shape)
def filter_signal(x,tau):
 u=x.copy()
 alpha=np.exp(-1/tau)
 for j in range(1,len(x[0])):u[:,j]=alpha*u[:,j-1]+(1-alpha)*x[:,j]
 return u
def local(v,mech,tau):
 # Estimate each contrast's response to a single mechanical indicator
 # with a 30 kW (or 3 kPa) equivalent prior on its slope.
 q=v[:,:128,10:]
 z=q-q.mean(2,keepdims=True)
 u=v[:,:,1] if mech=='power' else v[:,:,5]*1000
 if tau:u=filter_signal(u,tau)
 p=u[:,:128].reshape(len(u),16,8).mean(2)
 ctr=z.reshape(len(z),16,8,8).mean(2);avgT=ctr.mean(1)
 d=p-p.mean(1,keepdims=True)
 k=(d[:,:,None]*ctr).sum(1)/((d*d).sum(1,keepdims=True)+(30 if mech=='power' else 3)**2)
 # Limit extrapolation away from previously observed levels.
 du=u[:,128:].reshape(len(u),8,16).mean(2)-p.mean(1,keepdims=True)
 bound=(np.ptp(p,1)[:,None]+(30 if mech=='power' else 3))*1.5
 correction=np.clip(du,-bound,bound)[:,:,None]*k[:,None]
 return (avgT-z[:,-8:].mean(1))[:,None,:]+correction
def baseline():
 common=regress(X,split(Y)[0])
 p={'history':common+split(T[:,:128].mean(1,keepdims=True)-B)[1],'hold':common+np.zeros_like(Y)}
 for h in ['power','pressure']:
  for tau in [0,8,24]:
   p[h+str(tau)]=common+local(V,h,tau)
 p['global']=common+regress(X,split(Y)[1])
 for k in ['isolated','full']:
  po=np.vstack([np.load(R/'pred.npz')[k],np.load(R/f'cov_open_{k}.npz')['out']])
  p['open_'+k]=po
  p['local_'+k]=common+split(po)[1]
 p['open_switch']=np.where(S[:,None,None]==1,p['open_full'],p['open_isolated'])
 p['open_hold']=np.zeros_like(Y)
 assert np.allclose(p['history'][:len(w)],np.load(R/'pred.npz')['cond_mean128'])
 return p
def diagnostics():
 rows=[];st=[]
 Z=T-T.mean(2,keepdims=True);power=V[:,:,1]
 for k in range(4):
  for j in range(2):
   ix=np.arange(128)+128*j
   q=power[:,ix[-16:]].mean(1)-power[:,ix[:16]].mean(1)
   ok=(F==k)&(abs(q)>=60)
   d=(Z[ok][:,ix[-16:]].mean(1)-Z[ok][:,ix[:16]].mean(1))*100/q[ok,None]
   med=by(d,G[ok])
   for i in range(8):
    rows.append([k,j,i+1,len(d),len(med),np.median(med[:,i]),np.median(abs(med[:,i])),sum(med[:,i]>0)])
  for i,name in enumerate(labels):
   mask=(S==i)&(F==k)
   common,local0=split(Y)
   st.append([k,name,mask.sum(),len(set(G[mask])),np.median(abs(common[mask]).mean((1,2))),np.median(abs(local0[mask]).mean((1,2))),int((np.ptp(power[mask,128:],axis=1)>=60).sum())])
 pd.DataFrame(rows,columns='period half probe windows runs median_per100 median_abs positive'.split()).to_csv(D/'slopes.csv',index=False,float_format='%.7f')
 pd.DataFrame(st,columns='period phase windows runs median_common median_local motion_after'.split()).to_csv(D/'physical.csv',index=False,float_format='%.7f')
 print('checks',len(V),len(set(G[F==3])&set(G[F<2])))
if __name__=='__main__':diagnostics()

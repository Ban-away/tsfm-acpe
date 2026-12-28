from base24 import *
def inputset(key,h):
 if key=='actual':
  a=dict(np.load(O/'actual.npz'));ix=np.arange(len(a['t']))
  w,g,f,y,X=setup(a,ix,h)
  phys,_=stats(X,y,g,f);pred={'physics':phys}
  for label,folder in [('triple',O),('power',R)]:
   v=np.empty_like(y)
   for worker in (0,1):
    for k in range(1,7):
     u=np.load(folder/('actual%d_%d.npz'%(worker,k)))
     assert np.array_equal(u['t'],a['t'][worker::2])
     v[worker::2,k-1]=u['v']
   assert np.isfinite(v).all()
   z=phys.copy();z[:,:,2]=ridge(np.concatenate([X[0],v[:,:,2:3]],2),y[:,:,2],g,f)[0]
   pred[label]=fork(z,phys,v)
  pred['zero']=phys.copy();pred['zero'][:,:,3:]=0
 else:
  a=arrays();d=np.load(O/(key+str(h)+'.npz'));ix=d['idx']
  assert np.array_equal(ix,select(a,h,key=='stream'))
  w,g,f,y,X=setup(a,ix,h)
  pred={n:d[n] for n in ('physics','triple','power')}
  if key=='main':
   for label in ('forward','reverse'):
    data=np.load(R/(label+'.npz'));j=np.searchsorted(data['ix'],ix)
    assert np.array_equal(data['ix'][j],ix)
    v=data['v'][j,:h//16]
    assert np.isfinite(v).all()
    z=pred['physics'].copy();z[:,:,2]=ridge(np.concatenate([X[0],v[:,:,2:3]],2),y[:,:,2],g,f)[0]
    pred[label]=fork(z,pred['physics'],v)
  pred['zero']=pred['physics'].copy();pred['zero'][:,:,3:]=0
 return w,g,f,y,pred
def calc(key,h):
 label=key+str(h)
 guard=lock('phys'+label)
 w,g,f,y,pred=inputset(key,h)
 p=w[:,:,1]
 axial=w[:,:,4]
 shaft=axial/np.sqrt((w[:,:,6]+273.15)/288.15)
 x=np.stack([p,axial,shaft,w[:,:,8],w[:,:,5]*1000,w[:,:,9],w[:,:,2],w[:,:,3]],-1)
 start=x[:,56:64].mean(1)
 delta=x[:,-8:].mean(1)-start
 sign=np.sign(delta[:,0]);dur=h//16
 prior=np.ptp(w[:,:64,0],axis=1)>1
 if key=='actual':prior=np.std(p[:,:64],axis=1)>np.median(np.std(p[f==0,:64],axis=1))
 out=[];comp=[];stats0=[];delays=[]
 for part,b in [('fit',f==0),('cal',f==1),('late',f==2),('prior',(f==2)&prior),('quiet',(f==2)&~prior)]:
  if not b.any():continue
  loss={}
  for name,z in pred.items():
   e=meanby(losses(y[b],z[b]),g[b])
   loss[name]=e
   out.append([part,name,sum(b),len(e),*e.mean(0)])
  for name in ['triple','forward','reverse']:
   if name not in pred:continue
   for ref in ['power','triple','physics','zero']:
    if name==ref:continue
    for target,j in [('mean',2),('local',3),('probe',4)]:
     comp.append([part,name,ref,target,*ci(loss[name][:,j],loss[ref][:,j])])
  ok=b&(abs(delta[:,0])>=60)
  if not ok.any():continue
  for j,tag in enumerate(['power','gas_generator','corrected','power_turbine','pressure','mean','supply','vane']):
   v=delta[ok,j];s=sign[ok]
   metrics=np.column_stack([abs(v),v*s,(v*s>0)])
   r=meanby(metrics,g[ok])
   stats0.append([part,tag,sum(ok),len(r),np.median(abs(v)),*r.mean(0)])
  if key=='main':
   u=(x[ok,64:]-start[ok,None,:])*sign[ok,None,None]/abs(delta[ok,0])[:,None,None]*200
   curve=np.stack([np.median(u[g[ok]==s],0) for s in np.unique(g[ok])])
   terminal=curve[:,-8:].mean(1)
   for level in (.25,.5,.75):
    for j in (1,2,4):
     val=curve[:,:,[j,5]]
     end=terminal[:,[j,5]]
     over=val>=(end*level)[:,None]
     sustained=over[:,:-2]&over[:,1:-1]&over[:,2:]
     valid=sustained.any(1).all(1)&(end>0).all(1)
     if valid.any():
      lag=sustained[valid].argmax(1);diff=lag[:,1]-lag[:,0]
      delays.append([part,j,level,len(curve),valid.sum(),*np.median(lag,0),np.median(diff),sum(diff>0)])
 write(label+'_score',out,'part model events groups shaft pressure mean local probe')
 write(label+'_ci',comp,'part model ref target groups better estimate reference delta low high')
 write(label+'_response',stats0,'part field events groups median_abs mean_abs along agree')
 if delays:write(label+'_phase',delays,'part upstream level groups eligible early thermal difference later')
 atomic(R/(label+'.npz'),g=g,f=f,y=y,p=p,prior=prior,**pred)
 print('COMPLETE',label)
if __name__=='__main__':
 for key,h in ([('main',32),('main',96),('stream',96)] if sys.argv[1]=='steps' else [('actual',96)]):calc(key,h)

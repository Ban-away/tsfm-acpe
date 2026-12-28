from pairnet23 import pairs,injection
from fit23 import *
from monitor22 import correction,quantile,score
def temp_error(y,v):
 return (y[:,:,2:3]-v[:,:,2:3])+(y[:,:,3:]-v[:,:,3:])
def expand(x):
 med=np.median(x,axis=-1,keepdims=True)
 return np.concatenate([med,x-med],-1)
def external(a,ext,wext,vext,h,broad):
 ix=select(a,h,broad)
 w,g,f,y,X=setup(a,ix,h)
 actual=load(a,'triple',ix,h);base=actual.copy()
 base[:,:,2]=np.load(R/(('stream' if broad else 'main')+str(h)+'.npz'))['triple'][:,:,2]
 j=np.flatnonzero(f==0)
 assert not set(g[j])&set(a['g'][ext])
 w2=np.concatenate([w[j],wext])
 z=channels(w2);z-=z[:,56:64].mean(1,keepdims=True)
 truth=z[:,64:].reshape(len(w2),-1,16,11).mean(2)
 v=np.concatenate([actual[j],vext]);fx=features(w2,z)[0]
 n=len(j);groups=np.r_[g[j],a['g'][ext]]
 # Only the original fit segments set coefficients and scaling.
 p,_=ridge(np.concatenate([fx,v[:,:,2:3]],2),truth[:,:,2],groups,np.r_[np.zeros(n),np.ones(len(ext))])
 v[:,:,2]=p
 return temp_error(truth[n:],v[n:])
def main():
 guard=lock('p_eval')
 a=arrays();rows=[];bgs=[];checks=[]
 for h in (32,96):
  ix,j=pairs(a,h);dt=a['t'][ix]-a['t'][j];k=h//16
  g=a['g'][ix];f=a['f'][ix];cal=f==1;b=f==2
  old=external(a,j,a['w'][j],load(a,'triple',j,96),96,True)
  col=dt//16-1;assert ((col+1)*16<=dt).all() and (col>=1).all()
  last=old[np.arange(len(ix)),col][:,None,:]
  w=a['w'][ix,:64+h];e=external(a,ix,w,load(a,'triple',ix,h),h,False)
  u=np.load(R/('main%d.npz'%h));w0,g0,f0,y0,_=setup(a,u['idx'],h)
  assert np.max(abs(e-temp_error(y0,u['triple'])[np.searchsorted(u['idx'],ix)]))<1e-6
  P=correction(k,.2)
  conf={}
  for alpha in (0.,.8,1.):
   temp=P@e+alpha*last
   base=expand(temp)
   # A single maximum over both families. Only calibration segments set centers, scales and the bound.
   median=np.median(base[cal],0)
   scale=np.maximum(1.4826*np.median(abs(base[cal]-median),0),.02)
   q=abs(score((base-median)/scale)).max((1,2))
   limit=quantile(q[cal],g[cal],.95)
   conf[alpha]=(median,scale,limit,q<=limit)
   for label,flag in [('cal',cal),('late',b)]:
    bgs.append([h,alpha,label,flag.sum(),len(set(g[flag])),limit,meanby(q[flag]>limit,g[flag]).mean(),meanby(abs(temp[flag]).mean((1,2)),g[flag]).mean()])
  for shape in ['step','rise']:
   for cat in ['common','single']:
    data={alpha:[] for alpha in conf}
    for worker,sign in enumerate([-1,1]):
     z=np.load(R/('pair_'+shape+'_'+cat+str(worker)+'.npz'))
     l=np.searchsorted(z['idx'],ix);assert np.array_equal(z['idx'][l],ix) and np.array_equal(z['prev'][l],j)
     probe=z['probe'][l]
     ws=injection(w,dt,shape,cat,sign,probe)
     ee=external(a,ix,ws,z['v'][l,:k],h,False)
     # Prior onset is exactly the first start. Its entire history and predictors are unchanged.
     gain=np.ones((len(dt),96)) if shape=='step' else (np.arange(96)[None,:]/dt[:,None]).clip(0,1)
     shift=(gain.reshape(-1,6,16).mean(2))[np.arange(len(dt)),col]
     pulse=2*sign*shift[:,None,None]*(np.ones((len(dt),1,8)) if cat=='common' else np.eye(8)[probe,None])
     target=np.zeros(len(dt),int) if cat=='common' else 1+probe
     for alpha,(mu,sd,limit,clean) in conf.items():
      res=expand(P@ee+alpha*(last+pulse))
      off=expand(P@e+alpha*last)
      effect=(res-off)[np.arange(len(dt)),:,target]*sign/2
      v=score((res-mu)/sd)
      flag=(abs(v)>limit).any(1)
      right=((v[np.arange(len(dt)),:,target]*sign>limit).any(1))&(flag.sum(1)==1)&clean
      data[alpha].append(np.column_stack([effect[:,0],effect[:,-1],effect.mean(1),right]))
    for alpha,item in data.items():
     q=meanby(np.mean(item,0)[b],g[b]);rows.append([h,shape,cat,alpha,b.sum(),len(q),*q.mean(0)])
     if alpha:
      ref=meanby(np.mean(data[0.],0)[b],g[b])
      checks.append([h,shape,cat,alpha,*ci(q[:,-1],ref[:,-1])])
  print('pairs',h,'ok')
 write('pair_bg',bgs,'seconds carry cohort events segments cutoff confirmation mae')
 write('pair_replay',rows,'seconds shape family carry events segments first last retained exact')
 write('pair_gain',checks,'seconds shape family carry segments lower current reference difference low high')
 print('COMPLETE')
if __name__=='__main__':main()

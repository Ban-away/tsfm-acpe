from data11 import *
from state10 import thermal,align,lam
def weights(g):
 _,i,n=np.unique(g,return_inverse=True,return_counts=True)
 w=1/n[i];return w/w.sum()
def scaled(z,tr):
 sub=z[tr].reshape(-1,z.shape[-1])
 return np.clip((z-sub.mean(0))/sub.std(0).clip(1e-6),-10,10)/np.sqrt(z.shape[-1])
def reg(x,y,g,mask,offset=0,fallback=False):
 tr,ca,_=mask
 a=x[tr].reshape(-1,x.shape[-1]);w=np.repeat(weights(g[tr]),x.shape[1])/x.shape[1]
 b=a.T*w
 y0=(y-offset)[tr].reshape(-1)
 z=np.stack([x@np.linalg.solve(b@a+l*np.eye(a.shape[1]),b@y0)+offset for l in lam])
 if fallback:z=np.concatenate([offset[None],z])
 err=abs(z[:,ca]-y[ca]).mean(2)@weights(g[ca])
 return z[err.argmin()]
def project(w):
 y=history(w)[:,:,:3]
 a=y.reshape(len(w),8,8,3).mean(2)
 return (a[:,:-1]-a[:,-1:]).reshape(len(w),-1)
def evaluate(h):
 src=np.load(R/'hold.npz')
 i=src['i'+str(h)]
 t=src['time'][i];g=src['run'][i];w=src['pre'][i];mask=split(t,g)
 tr,ca,te=mask
 ids,ss,eg,em,Y,P,H=align(h)
 ey=Y[:,:,2];y=src['y'+str(h)][:,ss,2]
 ew=raw[ids,192:256]
 pre=np.vstack([w,ew]);n=len(w)
 obs=np.concatenate([y,ey])
 q=history(pre)[:,:,2]
 preds={'constant':np.zeros_like(obs),'last4':np.repeat((q[:,-4:].mean(1)-q[:,-8:].mean(1))[:,None],len(ss),axis=1)}
 d=q[:,-8:].mean(1)-q[:,-16:-8].mean(1)
 preds['decay']=d[:,None]*(1-np.exp(-(ss+4.5)/16))*2
 for rd in range(4):
  f=np.load(R/f'native{rd}.npz');a=np.load(old/f'native{rd}.npz')
  assert np.array_equal(f['ids'],np.arange(len(src['pre'])))
  lut={v:k for k,v in enumerate(a['ids'])}
  ix=[lut[v] for v in ids]
  for mode in ['uni','group']:
   preds[mode+str(rd)]=np.vstack([f[mode][i][:,ss,2],a[mode][ix][:,ss,2]]).astype(float)
  if not rd:mismatch=f['mismatch'][i][:,ss,2].astype(float)
 gain=[]
 for key,b in list(preds.items()):
  if key=='constant':continue
  levels=np.arange(31)/20
  loss=np.array([abs(v*b[:n][ca]-y[ca]).mean(1)@weights(g[ca]) for v in levels])
  coeff=levels[loss.argmin()]
  gain.append([h,key,coeff,loss.min()])
  preds[key+'_cal']=b*coeff
 def direct(x,offset):
  x=scaled(x,np.r_[tr,np.zeros(len(ew),bool)])
  a=np.c_[x,np.ones(len(x))]
  z=a[:n][tr];u=z.T*weights(g[tr])
  options=np.stack([a@np.linalg.solve(u@z+l*np.eye(z.shape[1]),u@(y-offset[:n])[tr])+offset for l in lam])
  pick=(abs(options[:,:n][:,ca]-y[ca]).mean(2)@weights(g[ca])).argmin()
  return options[pick]
 feat=project(pre)
 for key,x in [('ridgeT',feat[:,2::3]),('ridge3',feat),('ridge64',(history(pre)[:,:,:3]-history(pre)[:,-8:,:3].mean(1,keepdims=True)).reshape(len(pre),-1))]:
  preds[key]=direct(x,np.zeros_like(obs))
 # Independent trend forecast held fixed. No fitting of the hold forecast on steps.
 out={k:b[:n] for k,b in preds.items()};out['mismatch']=mismatch
 atomic(R/f'control{h}.npz',ss=ss,**out)
 step={}
 p=scaled(P,em[0]);f=np.concatenate([p,np.ones_like(p[:,:,:1]),scaled(thermal(ids,ss),em[0])],2)
 hist=scaled(H,em[0])
 for name,b in preds.items():
  if name not in ['constant','decay_cal','last4_cal','ridge3','ridgeT','ridge64','group0','uni0'] and not name.endswith('_cal'):continue
  for label,x in [('load',f[:,:,:p.shape[-1]+1]),('state',f)]:
   base=reg(x,ey,eg,em,b[n:])
   step[label+'_'+name]=base
   if label=='state':step['strong_'+name]=reg(hist,ey,eg,em,base,True)
 s=np.load(old/f'state{h}.npz')
 assert np.array_equal(s['ids'],ids) and np.array_equal(s['ss'],ss)
 for a,b in [('load','phys'),('state','combined'),('strong','combined_history_0')]:
  err=np.max(abs(s[b][:,:,2]-step[a+'_constant']))
  print(h,a,err);assert err<1e-6
 step['S10_added']=np.load(old/f'extra{h}.npz')['combined_history_0_group0'][:,:,2]
 atomic(R/f'step{h}.npz',ss=ss,ids=ids,**step)
 return gain
if __name__=='__main__':
 gain=evaluate(32)+evaluate(96)
 pd.DataFrame(gain,columns='seconds method coeff calibration_mae'.split()).to_csv(D/'gains.csv',index=False)

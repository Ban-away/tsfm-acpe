from pairs23 import *
from abrupt22 import pulse,local,calc
def evaluate(w,e,g,cal,b,kind):
 k=e.shape[1];P=correction(k,.2)
 raw=P@e
 med=np.median(expand(raw[cal]),0)
 sd=np.maximum(1.4826*np.median(abs(expand(raw[cal])-med),0),.02)
 def scores(data,x):
  q=score((expand(P@data)-med)/sd)
  loc=pulse(local(x)) if kind=='pulse' else q[:,:,1:]
  return q[:,:,:1],loc
 def mag(q,L):
  return np.stack([abs(q).max((1,2)),abs(L).max((1,2))],1)
 ts=mag(*scores(e,w))
 ref=np.array([quantile(x,g[cal],.9) for x in ts[cal].T])
 lim=ref*quantile((ts[cal]/ref).max(1),g[cal],.95)
 bg=(ts>lim).any(1)
 def classify(z,x,probe,cat,sign):
  q,L=scores(z,x)
  pos=np.column_stack([(sign*q[:,:,0]>lim[0]).any(1),(sign*L>lim[1]).any(1)])
  neg=(sign*q[:,:,0]<-lim[0]).any(1)|(sign*L< -lim[1]).any((1,2))
  target=np.column_stack([np.full(len(pos),cat=='common'),np.eye(8,dtype=bool)[probe]&(cat=='single')])
  return (pos==target).all(1)&~neg&~bg
 return meanby(bg[cal],g[cal]).mean(),meanby(bg[b],g[b]).mean(),classify
def main():
 guard=lock('first');rows=[];a=arrays()
 ix,j=pairs(a,32);dt=a['t'][ix]-a['t'][j]
 g=a['g'][ix];f=a['f'][ix];cal=f==1;b=f==2
 assert (dt>=32).all()
 for prior,indices in [(True,j),(False,ix)]:
  w=a['w'][indices,:96]
  e=external(a,indices,w,load(a,'triple',indices,32),32,prior)
  refs={kind:evaluate(w,e,g,cal,b,kind) for kind in ['blocks','pulse']}
  for shape in ['step','rise']:
   for cat in ['common','single']:
    data={q:[] for q in refs}
    for worker,sign in enumerate([-1,1]):
     z=np.load(R/('pair_'+shape+'_'+cat+str(worker)+'.npz'));l=np.searchsorted(z['idx'],ix)
     probe=z['probe'][l]
     if prior:
      ws=w.copy()
      shift=np.ones((len(w),32)) if shape=='step' else (np.arange(32)[None,:]/dt[:,None]).clip(0,1)
      sig=2*sign*shift[:,:,None]*(np.ones((len(w),1,8)) if cat=='common' else np.eye(8)[probe,None])
      ws[:,64:,-8:]+=sig
      ee=e+sig.reshape(len(w),2,16,8).mean(2)
     else:
      ws=injection(w,dt,shape,cat,sign,probe)
      ee=external(a,ix,ws,z['v'][l,:2],32,False)
     for mode,(bc,bt,fn) in refs.items():data[mode].append(fn(ee,ws,probe,cat,sign))
    for mode,(bc,bt,fn) in refs.items():
     rows.append(['first' if prior else 'second',mode,shape,cat,sum(b),len(set(g[b])),bc,bt,meanby(np.mean(data[mode],0)[b],g[b]).mean()])
 write('first',rows,'start method shape family events segments calibration background exact')
 print('COMPLETE')
if __name__=='__main__':main()

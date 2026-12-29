"""Boundary check after fitting the scales: both signs of shifts, never used for inference."""
from common44 import *
from scale44 import boot,ci
def main():
 h=lock('timing')
 d=data();y=np.load(R/'bench.npz')['truth']
 rows=[];head=[];pairs=[]
 for phase in range(5):
  for direction,s in [('rise',1),('fall',-1)]:
   m=(d['p']==phase)&(s*d['dp']>=60)
   if phase==4:m&=~d['overlap']
   g=d['g'][m];p=d['x'][m,:,0].astype(float);z=y[m]
   # Exact same 86 seconds for all signed shifts. Positive shift means response later.
   q=z[:,:86];yy=(q*q).sum(1).clip(1.e-10)
   losses=[]
   for k in range(-10,21):
    u=p[:,320-k:406-k]-p[:,312-k:320-k].mean(1,keepdims=True)
    xy=np.einsum('nt,ntc->nc',u,q).clip(0)
    losses.append(1-xy**2/((u*u).sum(1)[:,None].clip(1.e-10)*yy))
   opt,b=boot(by(np.stack(losses,2),g));opt-=10;b-=10
   for j,name in enumerate(['speed','pressure','temperature']):
    rows.append([phase,direction,name,len(g),len(set(g)),opt[j],*ci(b[:,j])])
   a=np.concatenate([p[:,320:,None],z],axis=2)*s
   end=a[:,-8:].mean(1);ok=(end>0).all(1)
   times=[]
   for f in [.2,.5,.8]:
    test=a>=f*end[:,None]
    test=test[:,:-2]&test[:,1:-1]&test[:,2:]
    ok&=test.any(1).all(1);times.append(test.argmax(1)+1)
   t=np.stack(times,axis=-1)[ok];g=g[ok]
   for j,name in enumerate(['power','speed','pressure','temperature']):
    vals=np.c_[t[:,j],t[:,j,2]-t[:,j,0]]
    head.append([phase,direction,name,len(a),len(t),len(set(g)),*np.median(vals,axis=0)])
   for j in (0,1,2):
    v=t[:,3,1]-t[:,j,1]
    pairs.append([phase,direction,['T-load','T-N','T-P'][j],len(v),*np.quantile(v,[.1,.5,.9])])
 write('signed',rows,'phase direction channel n groups lag low high')
 write('passage',head,'phase direction channel eligible paired groups t20 t50 t80 width')
 write('passage_pair',pairs,'phase direction channel n q10 median q90')
if __name__=='__main__':main()

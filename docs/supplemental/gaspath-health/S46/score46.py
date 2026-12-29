"""Assess all methods on the same clocks; block count is not a replicate count."""
from common46 import *
labels='risk speed pressure temp bg N P T rampN rampP rampT'.split()
def scores(r,mode):
 if mode=='mean':return r.mean(1)
 u,v=r[:,-2],r[:,-1]
 return np.sign(u)*np.minimum(abs(u),v*np.sign(u)).clip(0)
def limit(x,g):
 w=weights(g)
 q=lambda t:np.quantile(t,.99,method='inverted_cdf',weights=w)
 L=np.array([q(abs(col)) for col in x.T])
 B=q((abs(x)/L).max(1))
 return L,B
def assess(r,mode,c,g):
 z=scores(r,mode)
 L,B=limit(z[c],g[c])
 F=(abs(z)/L>B).any(1)
 hit=[]
 for w in [np.ones(30),(np.arange(30)*16+8.5)/480]:
  delta=w[:,None]*amp
  if mode=='mean':h=sum(.5*((s*z+delta.mean(0))/L>B) for s in [-1,1])
  else:h=sum(.5*((s*r[:,-2:]+delta[-2:])/L>B).all(1) for s in [-1,1])
  hit.append(h*~F[:,None])
 cal=weights(g[c])@F[c]
 assert cal<=.010001
 return np.column_stack([F,*hit]),[*L,B,*(L*B),cal]
def sets(d):
 for k in (1,2,3):
  f=d['p']==k
  for key,z in [('all',f),('active',f&d['active']),('regular',f&~d['active'])]:yield PH[k],key,z
def loadres(d):
 target=(d['x'][:,320:,1:].astype(float)-d['driver'][:,320:]).reshape(len(d['p']),30,16,3).mean(2)
 yield 'fixed','driver',target
 for card in range(3):
  with np.load(R/f'read{card}.npz') as vals:
   for name in vals:
    phase,k=name.split('_',1)
    yield phase,k,target-vals[name]
def main():
 hold=lock('score')
 d=data();g=d['g'];c=d['p']==1
 summary=[];times=[];contrasts=[];limits=[];arrays={};raw={}
 for stage,key,r in loadres(d):
  e=abs(r).mean(1)
  v=np.c_[(e/amp).mean(1),e]
  h=r.reshape(len(r),5,6,3)
  for mode in ['mean','end']:
   u,b=assess(r,mode,c,g)
   limits.append([stage,key,mode,*b])
   zz=np.c_[v,u]
   for phase,sub,sel in sets(d):
    t=by(zz[sel],g[sel]);k=(stage,key,phase,sub,mode)
    arrays[k]=t
    summary.append([*k,len(t),sum(sel),*t.mean(0)])
    if mode=='mean':
     w=weights(g[sel])
     for j in range(5):
      med=w@abs(h[sel,j]).mean(1)
      times.append([stage,key,phase,sub,j+1,(med/amp).mean(),*med])
   if mode=='mean':raw[stage+'_'+key]=zz
 for phase,sub,sel in sets(d):
  n=len(set(g[sel]));ix=np.random.default_rng(4601).integers(n,size=(5000,n))
  W=np.array([np.bincount(a,minlength=n) for a in ix])/n
  for regime in ['allfit','three']:
   for mode in ['mean','end']:
    def get(k):return arrays[('fixed' if k=='driver' else regime,k,phase,sub,mode)]
    pairs=[(k+'_pre',ctrl) for k in ['fine','slow','parallel','joined'] for ctrl in [k+'_rand','common','history','driver']]
    pairs += [('joined_pre',c0) for c0 in ['parallel_pre','slow_pre','fine_pre']]+[('parallel_pre','fine_pre'),('parallel_pre','slow_pre'),('history','common'),('joined_rand','parallel_rand')]
    for target,ctrl in pairs+[('interaction','zero')]:
     if target=='interaction':
      d0=get('joined_pre')-get('parallel_pre')-get('joined_rand')+get('parallel_rand')
     else:d0=get(target)-get(ctrl)
     q=np.quantile(W@d0,[.025,.975],axis=0)
     for j,k in enumerate(labels):
      if mode=='end' and j<4:continue
      contrasts.append([regime,target,ctrl,phase,sub,mode,k,n,sum(d0[:,j]<0),d0[:,j].mean(),*q[:,j]])
 write('metrics',summary,'regime method phase subset rule groups windows '+' '.join(labels))
 write('periods',times,'regime method phase subset period risk speed pressure temp')
 write('limits',limits,'regime method rule N P T joint boundN boundP boundT calibration')
 write('pairs',contrasts,'regime method control phase subset rule metric groups lower delta lo hi')
 save('marked',**raw)
 print(len(summary),len(contrasts),flush=True)
if __name__=='__main__':main()

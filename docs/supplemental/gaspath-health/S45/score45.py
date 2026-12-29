"""Paired window and segment-level checks. Calibration uses all calibration segments exactly once per predictor."""
from common45 import *
amp=np.array([20.,5.,1.])
cols='risk speed pressure temp bg bN bP bT N P T rampN rampP rampT'.split()
def criteria(res,lim):
 a,b=lim
 F=flags(res,lim)
 base=F.any(1)
 mae=abs(res[:,-1])
 output=[(mae/amp).mean(1),mae,base,F]
 for z in ([1,1],[72.5/96,88.5/96]):
  v=np.array(z)[:,None]*amp
  h=sum(.5*((s*res+v)/a>b).all(1) for s in (-1,1))
  output.append(h*(~base[:,None]))
 return np.column_stack(output)
def bunch(d):
 Y=np.load(O/'basis.npz')['Y'][:,-2:].astype(float)
 for name,pred in np.load(R/'readout.npz').items():
  yield name,[Y-pred]
 yield 'linear44',[Y-np.load(O/'linear.npz')['linear_specific'][:,-2:]]
 for name in ['internal','bare','random']:
  yield name+'44',residual(name)
def subsets(d):
 m=masks(d);p=d['p'];hi=d['hi'];dp=d['dp']
 for key in ('cal','late','disjoint','short'):
  j=m[key]
  for name,u in [('all',p>=0),('active',hi),('net',hi&(abs(dp)>=60)),('small',hi&(abs(dp)<60)),('rise',hi&(dp>=60)),('fall',hi&(dp<=-60)),('ordinary',~hi)]:
   if (j&u).any():yield key,name,j&u
def main():
 lk=lock('score')
 d=data();g=d['g'];c=d['p']==1
 limits=[];metrics=[];out={};tables=[];rows=[];pooled=[]
 for name,rr in bunch(d):
  vals=[]
  for i,r in enumerate(rr):
   t=rate(r[c],g[c]);a,b=t
   z=criteria(r,t)
   micro=weights(g[c])@z[c,4]
   assert 0<=micro<=.010001
   limits.append([name,i,*a,b,*(a*b),micro]);vals.append(z)
  scores=np.mean(vals,0);out[name]=scores
  for group,sub,j in subsets(d):
   v=by(scores[j],g[j]);info=[group,sub,name,len(g[j]),len(v)]
   metrics.append([*info,*v.mean(0)])
   pooled.append([*info,*scores[j].mean(0)])
 cases=[('split_pre',k) for k in ['none','raw_pre','split_rand','raw_rand','internal44','linear44','bare44','random44']]
 cases+=[('raw_pre','raw_rand'),('raw_pre','none'),('split_rand','raw_rand'),('none','internal44'),('none','linear44')]
 cases+=[('direct_split_pre',k) for k in ('direct_none','direct_raw_pre','direct_split_rand')]
 for phase,sub,j in subsets(d):
  if sub not in ('all','active','net','small','rise','fall'):continue
  tab={k:by(v[j],g[j]) for k,v in out.items()}
  n=len(tab['none'])
  if n<2:continue
  a=np.random.default_rng(4501).integers(0,n,size=(5000,n));wt=np.array([np.bincount(x,minlength=n) for x in a])/n
  for name,control in cases+[('interaction','zero')]:
   if name=='interaction':
    u=tab['split_pre']-tab['raw_pre']-tab['split_rand']+tab['raw_rand']
   else:u=tab[name]-tab[control]
   q=np.quantile(wt@u,[.025,.975],axis=0)
   for i,label in enumerate(cols):
    rows.append([phase,sub,name,control,label,n,sum(u[:,i]<0),u[:,i].mean(),*q[:,i]])
 write('limits',limits,'method replica N P T joint boundN boundP boundT calibration')
 for mode,table in [('metrics',metrics),('pool',pooled)]:write(mode,table,'phase subset method windows groups '+' '.join(cols))
 write('pairs',rows,'phase subset method control metric groups lower delta lo hi')
 save('scores',**out)
 print('metrics',len(metrics),'paired checks',len(rows))
if __name__=='__main__':main()

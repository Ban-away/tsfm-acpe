from common45 import *
from scipy.spatial.distance import cdist
def main():
 guard=lock('cover')
 d=data();p=d['p'];g=d['g'];c=d['c'];h=d['hi'];dp=d['dp'];x=d['x'][:,:,0].astype(float)
 M=masks(d)
 L=abs(dp)>=60
 hist=x[:,256:320].reshape(-1,4,16).mean(2)
 path=x[:,320:].reshape(-1,6,16).mean(2)/np.where(L,dp,1.)[:,None]
 mid=c[:,0]+dp/2
 def distances(a,b):
  am=abs(np.log(abs(dp[a,None]/dp[b])))/np.log(1.25)
  diff=lambda y:abs(y[a,None]-y[b])
  near=(g[a,None]!=g[b])&(dp[a,None]*dp[b]>0)
  z=np.maximum(am,diff(mid)/150);z[~near]=np.inf
  X=np.maximum(z,np.maximum(diff(c[:,1])/2,diff(c[:,2])/.5))
  H=np.maximum(X,cdist(hist[a],hist[b])/120)
  W=np.maximum(H,cdist(path[a],path[b])/(.30*np.sqrt(6)))
  return {n:A.min(1) for n,A in zip(['power','point','history','full'],[z,X,H,W])}
 outs=[];mains=[];summ=[];packed={};base={}
 for method in ['internal','outside','bare','random']:
  r=residual(method);F=marks(d,r);C=np.concatenate([F.any(2,keepdims=True),F],2).mean(0)
  base[method]=np.c_[C,abs(r[:,:,-1]).mean(0)]
  ref=pd.read_csv('reports/s44_codex/detection_avg.csv').query("method==@method and blocks==2 and phase=='late' and subset=='active'").bg.item()
  i=M['late']&h
  assert abs(ref-weights(g[i])@C[i,0])<1e-8
 def compute(j,name):
  if not len(j):return [0,0,*([-1]*8)]
  u=base[name][j]
  return [len(j),len(set(g[j])),u[:,0].mean(),*(weights(g[j])@u)]
 for phase,sel in M.items():
  for label,sub in [('all',h),('small',h&~L),('net',h&L),('rise',h&(dp>=60)),('fall',h&(dp<=-60)),('above600',h&(abs(dp)>600)),('ordinary',~h)]:
   j=np.flatnonzero(sub&sel)
   for name in base:summ.append([phase,label,name,*compute(j,name)])
  for ref in ['fit','cal']:
   if phase=='fit' and ref=='cal':continue
   a=np.flatnonzero(h&sel&L);b=np.flatnonzero(M[ref]&L)
   z=distances(a,b)
   for key,dis in z.items():
    for width in (1,1.5):
     inside=dis<=width
     for side,t in [('in',a[inside]),('out',a[~inside])]:
      outs.append([phase,ref,key,width,side,*compute(t,'internal')])
      if key=='full':
       for name in base:mains.append([phase,ref,width,side,name,*compute(t,name)])
   if ref=='cal':
    idx=np.zeros(len(g),int);idx[a]=np.where(z['full']<=1,1,np.where(z['full']<=1.5,2,3))
    packed[phase]=idx
 save('reference',**packed,**base)
 cols=' windows groups pool_bg bg N P T speed pressure temp'
 write('coverage',outs,'phase origin step width match'+cols)
 write('support',mains,'phase origin width match method'+cols)
 write('original',summ,'phase subset method'+cols)
if __name__=='__main__':main()

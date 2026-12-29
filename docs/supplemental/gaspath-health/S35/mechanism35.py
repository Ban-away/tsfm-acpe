"""Equal total standardized ridge penalty for the thermal mechanism contrasts."""
from base35 import *
def main():
 h=lock('mechanism')
 d=data();g,p,y=d['g'],d['p'],d['y'][:,2]
 train=np.unique(g[p==0]);assert len(train)==28
 B=features(d['x'].astype(float),p==0)
 u=B['free'];assert u.shape[1]==53
 a=np.load('runs/s34_codex/sample.npz');j=a['p']<3
 assert np.array_equal(a['g'][j],g[p<3])
 b=np.load('runs/s34_codex/thermal0.npz');e=np.load(R/'extra0.npz')
 def v(k):return np.vstack([b[k][j],e[k]]).astype(float)
 z=np.c_[u,v('prior')]
 X={'base':u[:,:41],'force':u[:,:47],'sum':B['lag'],'free':u,'prior':z,'whole':np.c_[z,v('whole')],'split':np.c_[z,v('split')]}
 rows=[];pairs=[]
 for penalty in [.00053,.0053,.053]:
  for n in (14,21,28):
   tr=np.isin(g,train[:n]);te=np.isin(g,train[n:n+7]) if n<28 else p>=2
   pred={}
   for k,x in X.items():
    if penalty==.0053 and n==28 and k=='free':pred[k]=np.load(R/'base.npz')['free'][te,2]
    else:pred[k]=solve(x,y,g,d['dp'],tr,te,penalty/x.shape[1],.15,1.e6)
   for label,flag in ([('forward'+str(n),te)] if n<28 else [('post',p==2),('short',p==3)]):
    gp=g[flag];ng=len(np.unique(gp));vals={}
    for k,out in pred.items():
     z=by(abs(y[flag]-out[flag[te]]),gp)
     rows.append([penalty,label,k,ng,len(gp),z.mean()])
     vals[k]=z
    ind=np.random.default_rng(202635).integers(ng,size=(5000,ng))
    for k,c in [('force','base'),('sum','force'),('free','force'),('free','sum'),('prior','free'),('split','whole'),('split','free'),('split','prior')]:
     a=vals[k]-vals[c]
     pairs.append([penalty,label,k,c,ng,sum(a<0),a.mean(),*np.quantile(a[ind].mean(1),[.025,.975])])
 write('mechanism',rows,'penalty sample method groups windows mae')
 write('mechanism_diff',pairs,'penalty sample method control groups wins delta low high')
if __name__=='__main__':main()

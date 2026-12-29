"""Post hoc magnitude diagnostic only. Never select a deployed output using a target."""
from common36 import *
from alarm36 import groups
from robust32 import solve
def main():
 guard=lock('gain')
 d=data();m=np.load(R/'regressors.npz')['state']
 p=d['p'];tr=p==0;y=d['y'][:,2]
 native=np.load(R/'net0.npz')
 ref=native['hold'][:,2,-1].astype(float)
 b=native['native'][:,2,-1].astype(float)
 u=np.load(R/'message0.npz')['m16'][:,2,-1].astype(float)
 v=np.load(R/'message_predictions.npz')
 rows=[]
 for key,features in [('',m),('_base',m[:,:53])]:
  x=np.c_[features,ref,b-ref];z=np.c_[features,ref,u-ref]
  X=np.r_[x,z]
  a,c=np.split(solve(X,np.tile(y,2),np.tile(d['g'],2),np.tile(d['dp'],2),np.r_[tr,np.zeros_like(tr)],np.ones(len(X),bool),.0053/x.shape[1],.15,1e6),2)
  assert np.allclose(v['native'+key],a,atol=1e-8)
  beta=((u-b)@(c-a))/((u-b)@(u-b))
  assert np.max(abs((c-a)-(u-b)*beta))<1.e-8
  for name,f in [('unchanged',c),('refitted',v['m16'+key])]:
   for phase,sub,j in groups(d):
    g=d['g'][j]
    r=y[j]-a[j];q=y[j]-f[j]
    oracle=np.where(r*q<=0,0.,np.minimum(abs(r),abs(q)))
    improvements=abs(r)-oracle
    assert (improvements>=-1.e-9).all()
    info=np.c_[abs(r),abs(q),abs(u[j]-b[j]),abs(a[j]-f[j]),(abs(q)<abs(r)),improvements]
    rows.append([key or 'main',name,phase,sub,len(g),len(set(g)),beta,*by(info,g).mean(0)])
 write('gain',rows,'design readout phase subset windows groups slope original changed raw_shift final_shift improved ceiling')
 print('ok')
if __name__=='__main__':main()

"""Unchanged S46 two-branch readout. Refit only the previously unavailable controls."""
from common47 import *
from fit46 import pieces,blockcols,solve
from transfer46 import predict
def build(tag):
 d=sample(tag)
 a,h,z,v,y=pieces(d)
 return d,a,h,z,v,y
def pair(name,tag):
 if name in ('last','tail'):return None
 q=np.load(R/(name+'.npz'))[tag]
 assert np.isfinite(q).all() and q.shape[0]==2
 return q
def design(info,net,j,name):
 d,a,h,z,v,y=info
 A,X=blockcols(a,h,z,v,j,None,'common')
 if net is not None:
  X=np.concatenate([X,net[:,:,:,j].transpose(1,2,0)],2)
 else:
  h0=d['x'][:,304:320,j+1]-d['driver'][:,304:320,j]
  if name=='last':A=np.c_[A,h0[:,-1],h0[:,-4:].mean(1)]
  elif name=='tail':A=np.c_[A,h0]
  else:raise ValueError(name)
 return A,X
def main(args):
 assert_ready()
 pfx=args[0];lk=lock('head'+pfx)
 a,b=build('original'),build('other')
 d=a[0];y=a[-1];train=d['p']==0;g=d['g']
 for name in args:
  key='head_'+name
  if (R/(key+'.npz')).exists():
   assert (D/(key+'.csv')).exists()
   continue
  if name not in ('last','tail'):
   import time
   for step in range(480):
    if (D/(name+'.csv')).exists():break
    time.sleep(5)
   assert (D/(name+'.csv')).exists(),name
  n0,n1=pair(name,'original'),pair(name,'other')
  h0=np.empty_like(y);h1=np.empty_like(b[-1]);params=[];err=0
  for j,L in enumerate((3.,1.,.15)):
   A,X=design(a,n0,j,name)
   h0[:,:,j],beta=solve(A,X,y[:,:,j],g,train,L)
   err=max(err,abs(predict(A,X,beta)-h0[:,:,j]).max())
   B,Z=design(b,n1,j,name)
   h1[:,:,j]=predict(B,Z,beta)
   params.append(beta)
  assert err<1.e-7
  assert np.isfinite(h0).all() and np.isfinite(h1).all()
  save(key,original=h0,other=h1,beta=np.stack(params))
  write(key,[[name,len(h0),len(h1),A.shape[1]+X.shape[2],err]],'method primary_windows other_windows columns replay_error')
  print(name,err,flush=True)
if __name__=='__main__':main(sys.argv[1:])

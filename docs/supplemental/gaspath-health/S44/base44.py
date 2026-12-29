from common44 import *
from robust32 import solve
def base(d,B):
 g=d['g'];p=d['p'];ctx=B['context'];Y=B['Y'];r={}
 for name in ['specific','shared','instant']:
  Z=B[name].astype(float).sum(-1);a=np.empty_like(Y)
  for j in range(3):
   for k in range(6):
    x=np.column_stack([ctx,Z[:,k,j],Z[:,k,j,None]*ctx[:,:3]])
    a[:,k,j]=solve(x,Y[:,k,j],g,d['dp'],p==0,p>=0,.0053/x.shape[1],[3.,1.,.15][j],1.e6)
  r['linear_'+name]=a
 return r
def controls(d):
 yield from dict(np.load(R/'linear.npz')).items()
 a=np.load('runs/s36_codex/physical.npz')
 for key in ['fixed','state']:
  yield key,a[key][:,None]
 q=np.load('runs/s35_codex/predictions.npz')
 for key in ['time5','power5','neighbor','fir','gru_res','tcn_res','a4_res','random_res','bare_res','split']:
  v=np.full_like(d['y'],np.nan);v[d['p']<4]=q[key]
  yield 's35_'+key,v[:,None]
 yield 'native',np.load('runs/s36_codex/net0.npz')['native'].transpose(0,2,1)
if __name__=='__main__':
 h=lock('linear');assert not (R/'linear.npz').exists()
 d=data();B=dict(np.load(R/'basis.npz'))
 save('linear',**base(d,B));print('done')

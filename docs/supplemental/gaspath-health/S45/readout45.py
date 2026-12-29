"""Equal information and penalties. Responses after the boundary never enter predictors."""
from common45 import *
from robust32 import solve
def pieces(d):
 f=np.load(R/'path.npz')['off']
 driver=f[:,320:].astype(float).reshape(-1,6,16,3).mean(2)
 H=d['x'][:,:320,1:]-f[:,:320]
 residuals=np.column_stack([H[:,-k:].mean(1) for k in (16,32,64,128,320)])
 fields=np.load(O/'basis.npz')
 return driver,np.c_[fields['context'],residuals],fields['specific'].astype(float).sum(-1),fields['Y'].astype(float)
def outputs(v):
 yield 'none',None
 for a,b in enumerate(['pre','rand']):
  yield 'raw_'+b,np.load(f'runs/s36_codex/net{a}.npz')['native'].transpose(0,2,1)-v
  yield 'split_'+b,np.load(R/f'frozen{a}.npz')['pred'].astype(float)
def main():
 guard=lock('readout')
 assert not (R/'readout.npz').exists()
 d=data();g=d['g'];p=d['p'];v,X,Z,Y=pieces(d)
 pred={};rows=[]
 for name,innov in outputs(v):
  pred['direct_'+name]=v if innov is None else v+innov
  val=np.empty_like(Y[:,-2:])
  for j,b in enumerate((3.,1.,.15)):
   for l,k in enumerate([4,5]):
    z=Z[:,k,j,None]
    x=np.c_[X,z,z*X[:,:3],v[:,:,j]]
    if innov is not None:x=np.c_[x,innov[:,:,j]]
    H=Y[:,k,j]-v[:,k,j]
    val[:,l,j]=v[:,k,j]+solve(x,H,g,d['dp'],p==0,p>=0,.0053/x.shape[1],b,1.e6)
  assert np.isfinite(val).all()
  pred[name]=val
  rows.append([name,x.shape[1],sum(p==0),len(set(g[p==0])),2,3])
  print('fit',name,x.shape[1],flush=True)
 save('readout',**{k:v0[:,-2:] for k,v0 in pred.items()})
 write('dimensions',rows,'method features windows groups blocks channels')
if __name__=='__main__':main()

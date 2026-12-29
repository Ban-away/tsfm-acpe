"""Replay saved networks and independently reconstruct robust calibration, including direction checks."""
from learner47 import *
from math47 import shifted
from heads47 import design,build,predict,pair
from evaluate47 import errors,allnames,subsets
def checkpoints():
 assert_ready();lock0=lock('replay')
 d=sample('original');o=sample('other')
 hist=d['x'][:,:320,1:]-d['driver'][:,:320]
 alt=o['x'][:,:320,1:]-o['driver'][:,:320]
 rows=[]
 class ShiftTCN(TCN):
  forward=shifted
 for key,kind in [('tcn',TCN),('gru',GRU)]:
  for seed in seeds:
   f=np.load(R/(key+str(seed)+'.npz'));original=f['original'];other=f['other']
   for k in range(5):
    ck=torch.load(R/(key+str(seed)+'_fold'+str(k)+'.pt'),map_location='cpu',weights_only=True)
    assert ck['source']==sig(D/'learner47.py',D/'protocol.md')
    net=Two(kind).cuda().eval();net.load_state_dict(ck['state'])
    ix=np.flatnonzero(d['folds']==k)
    take=ix[np.linspace(0,len(ix)-1,19,dtype=int)]
    x=hist[take];y=original[:,take]
    if k==4:
     j=np.linspace(0,len(alt)-1,19,dtype=int);x=np.concatenate([x,alt[j]]);y=np.concatenate([y,other[:,j]],1)
    with torch.no_grad():
     pred=net(T(x)).cpu().numpy()
     replay=abs(y-pred).max()
     alt_error=0.
     if key=='tcn':
      second=Two(ShiftTCN).cuda().eval();second.load_state_dict(ck['state'])
      alt_error=abs(pred-second(T(x)).cpu().numpy()).max()
    assert max(replay,alt_error)<.002,(key,k,replay,alt_error)
    rows.append([key,seed,k,len(x),replay,alt_error,*ck['loss']])
 write('replay',rows,'model seed fold checked max_error alternate_error loss0 loss20')
 print('replayed',len(rows),flush=True)
def readouts():
 hold=lock('readouts')
 rows=[]
 for tag in ['original','other']:
  z=build(tag)
  rng=np.random.default_rng(47001)
  idx=rng.choice(len(z[0]['g']),192,replace=False)
  for name in ['last','tail','rand123','rand789']+[k+str(s) for k in ['tcn','gru'] for s in seeds]:
   f=np.load(R/('head_'+name+'.npz'));b=f['beta'];H=f[tag]
   net=pair(name,tag);err=0
   for j in range(3):
    a,x=design(z,net,j,name)
    for ip in [0,5,29]:
     mat=np.column_stack([np.ones(len(idx)),a[idx],x[idx,ip]])
     err=max(err,abs(mat@b[j,ip]-H[idx,ip,j]).max())
   assert err<1e-7
   rows.append([name,tag,len(idx),err])
 write('heads',rows,'method sample checked max_error')
 print('readouts',len(rows),flush=True)
def thresholds():
 hold=lock('thresholds')
 d=sample('original');o=sample('other')
 g=d['g'];c=g[d['p']==1];n0=len(g);j=np.flatnonzero(d['p']==1)
 _,idx,count=np.unique(c,return_inverse=True,return_counts=True)
 def quant(x):
  i=np.argsort(x,kind='stable')
  return x[i[np.searchsorted(np.cumsum(1/count[idx[i]])/len(count),.99)]]
 table=pd.read_csv(D/'limits.csv',float_precision='round_trip').set_index('method')
 metrics=pd.read_csv(D/'metrics.csv',float_precision='round_trip').set_index(['method','sample','phase','subset'])
 rows=[]
 totals={k:0 for k in ['rand','tcn','gru']}
 def audit(key,r):
  a=r.mean(1)
  L=np.array([quant(abs(v)) for v in a[j].T]);B=quant((abs(a[j])/L).max(1))
  diff=abs(table.loc[key,['N','P','T','joint']].to_numpy(float)-np.r_[L,B]).max()
  assert diff<1.e-7
  f=(abs(a)/L>B).any(1)
  F=[f]
  for pattern in [np.ones(480),np.arange(1,481)/480]:
   inj=pattern.reshape(30,16).mean(1)[:,None]*amp
   F.append(np.mean([(s*(r+s*inj).mean(1)/L>B)&~f[:,None] for s in (-1,1)],axis=0))
  u=np.column_stack([abs(r).mean(1),*F,abs(r[:,:6]).mean(1)])
  err=0
  for tag,z,offset in [('original',d,0),('other',o,n0)]:
   for phase,sub,sel in subsets(z):
    if phase!='late' or sub not in ('active','all'):continue
    ref=metrics.loc[(key,tag,phase,sub),['speed','pressure','temp','bg','N','P','T','rampN','rampP','rampT','speed1','pressure1','temp1']].to_numpy(float)
    err=max(err,abs(weights(z['g'][sel])@u[offset+np.flatnonzero(sel)]-ref).max())
  assert err<1.e-8,(key,err)
  rows.append([key,diff,err])
 for key,r in errors(list(totals)):
  audit(key,r)
  for k in totals:
   if key in [k+str(s) for s in seeds]:totals[k]+=r/3
 for k in totals:audit(k+'_ensemble',totals[k])
 write('thresholds',rows,'method max_threshold_error max_score_error')
 print('thresholds',len(rows),flush=True)
if __name__=='__main__':
 {'replay':checkpoints,'heads':readouts,'thresholds':thresholds}[sys.argv[1]]()

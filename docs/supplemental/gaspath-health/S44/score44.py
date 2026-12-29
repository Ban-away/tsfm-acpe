from base44 import *
from train44 import TASKS,SEEDS
def subsets(d):
 p=d['p'];hi=d['hi'];o=d['overlap'];dp=d['dp']
 for k,name,mask in [(1,'cal',p==1),(2,'late',p==2),(3,'short',p==3),(4,'disjoint',(p==4)&~o)]:
  yield name,'all',mask
  yield name,'active',mask&hi
  if k==2:
   for label,i in [('ordinary',~hi),('rise',hi&(dp>0)),('fall',hi&(dp<0))]:
    yield name,label,mask&i
def bundle(d):
 for method in sum(TASKS,[]):
  for s in SEEDS:yield method,s,np.load(R/f'{method}_{s}.npz')['pred']
 for k,a in controls(d):yield k,0,a
def level(z,g):
 w=weights(g)
 def quant(x):
  i=x.argsort()
  return x[i[np.searchsorted(w[i].cumsum(),.99-1e-12)]]
 t=np.array([quant(v) for v in abs(z).T]);assert t.min()>0
 u=quant(np.max(abs(z)/t,1));return (t,u)
def pair(r):
 if r.shape[1]==1:return r[:,0]
 a,b=r[:,-2],r[:,-1]
 return np.sign(a)*np.maximum(0,np.minimum(abs(a),b*np.sign(a)))
def score(r,lim):
 k=r.shape[1];z=pair(r);t,u=lim;bg=(abs(z)/t>u).any(1)
 amp=np.array([20.,5.,1.])
 out=[bg[:,None]]
 for weights0 in [[1]*k,([72.5/96,88.5/96] if k==2 else [88.5/96]),[0]*(k-1)+[1]]:
  v=np.array(weights0)[None,:,None]*amp
  hit=sum(.5*(pair(s*r+v)/t>u) for s in (-1,1))
  out.append(hit*(~bg[:,None]))
 return np.column_stack(out)
def run():
 guard=lock('score')
 d=data();g=d['g'];cal=d['p']==1;Y=np.load(R/'basis.npz')['Y']
 rows=[];cuts=[];pairs=[];epochs=[];mae=[];C={};V={};mw=[];drop=[]
 for name,seed,a in bundle(d):
  if seed:
   obj=np.load(R/f'{name}_{seed}.npz')
   for e,loss,*err in obj['curve']:epochs.append([name,seed,int(e),loss,*err,int(e==obj['epoch'])])
  r=Y[:,-a.shape[1]:]-a
  valid=np.isfinite(r).all((1,2))
  if not valid.all():assert name.startswith('s35') and (valid==(d['p']<4)).all()
  for count in [1,2]:
   if count>r.shape[1]:continue
   residual=r[:,-count:]
   ca=pair(residual[cal])
   lim=level(ca,g[cal]);cuts.append([name,seed,count,*lim[0],lim[1]])
   for phase,sub,f in subsets(d):
    if not valid[f].all():continue
    groups=g[f];val=score(residual[f],lim)
    if phase=='cal' and sub=='all':assert weights(groups)@val[:,0]<=.0100001
    sv=by(val,groups)
    rows.append([name,seed,count,phase,sub,f.sum(),len(sv),*sv.mean(0),*val.mean(0)])
    if phase=='late' and sub=='active':
     V.setdefault((name,count),[]).append(sv)
     if name in ('internal','outside','shared','linear_specific','bare','random','fixed','state'):
      vals=[]
      for j in np.unique(g[cal]):
       m=g[cal]!=j;th=level(ca[m],g[cal][m]);vals.append(weights(groups)@score(residual[f],th))
      vals=np.array(vals)[:,[0,3,6]]
      drop.append([name,seed,count,*vals.min(0),*vals.max(0)])
    if count==1:
     e=abs(r[f,-1]);v=by(e,groups)
     mae.append([name,seed,phase,sub,f.sum(),len(v),*v.mean(0),*e.mean(0)])
     C.setdefault((phase,sub),{}).setdefault(name,[]).append(v)
 def contrast(values,id,labels,output):
  u={k:np.mean(z,axis=0) for k,z in values.items()}
  n=len(u['internal']);ii=np.random.default_rng(4400).integers(n,size=(5000,n))
  tests=[('internal',k,u['internal']-z) for k,z in u.items() if k!='internal']
  tests+=[('position_interaction','zero',u['internal']-u['outside']-u['random']+u['random_out'])]
  for b,c in [('random','random_out'),('linear_specific','linear_shared'),('linear_specific','linear_instant')]:
   tests.append((b,c,u[b]-u[c]))
  for b,c,q in tests:
   ci=np.quantile(q[ii].mean(1),[.025,.975],axis=0)
   for j,l in enumerate(labels): output.append([*id,b,c,l,n,(q[:,j]<0).sum(),q[:,j].mean(),*ci[:,j]])
 for (phase,sub),values in C.items():contrast(values,[phase,sub],['speed','pressure','temperature'],pairs)
 col='bg N P T rampN rampP rampT endN endP endT'
 for count in (1,2):
  contrast({k:v for (k,c),v in V.items() if c==count},[count],col.split(),mw)
 write('errors',mae,'method seed phase subset n groups speed pressure temperature poolN poolP poolT')
 write('calibration',cuts,'method seed blocks speed pressure temperature joint')
 write('curves',epochs,'method seed epoch loss speed pressure temperature selected')
 write('paired',pairs,'phase subset method control metric groups lower delta lo hi')
 write('detection',rows,'method seed blocks phase subset windows groups '+col+' '+' '.join('pool_'+k for k in col.split()))
 write('alarm_pairs',mw,'blocks method control metric groups lower delta lo hi')
 write('omit',drop,'method seed blocks minBG minT minRamp maxBG maxT maxRamp')
 for t in ('errors','detection'):
  f=pd.read_csv(D/(t+'.csv'));index=['method','phase','subset']+(['blocks'] if t=='detection' else [])
  b=f.drop(columns='seed').groupby(index,sort=False).mean().reset_index()
  write(t+'_avg',b.values.tolist(),' '.join(b.columns))
  print(t,len(f))
 print('done')
if __name__=='__main__':run()

"""Independent check from the held-out second measurements. No import of the scoring models."""
from common44 import D,R,np,pd,data,write,lock

def equal(g):
 _,i,c=np.unique(g,return_inverse=True,return_counts=True)
 return 1./(len(c)*c[i])
def agg(z,g):
 return np.stack([z[g==j].mean(0) for j in sorted(set(g))])
def cut(e,g):
 # Use the smaller absolute response only if all evaluated signs agree.
 w=equal(g)
 u=np.maximum(e.min(1),-e.max(1)).clip(0)
 def q(x):return np.quantile(x,.99,method='inverted_cdf',weights=w)
 a=np.array([q(v) for v in u.T])
 return a,q((u/a).max(1))
def calc(e,t,g):
 a,b=t
 z=e/a
 hit=((z>b).all(1)|(-z>b).all(1))
 alarm=hit.any(1)
 results=[alarm[:,None]]
 # Offset is averaged from 96 physical perturbations before applying the sign test.
 for seq in (np.ones(96),np.arange(1,97)/96,np.r_[np.zeros(80),np.ones(16)]):
  ramp=seq.reshape(6,16).mean(1)[-e.shape[1]:]
  v=ramp[None,:,None]*np.array([20.,5.,1.])
  flags=[(sgn*(e+sgn*v)/a>b).all(1)&(~alarm[:,None]) for sgn in (1,-1)]
  results.append(np.mean(flags,axis=0))
 return agg(np.column_stack(results+[hit,hit.sum(1)[:,None]>1]),g)
def main():
 h=lock('audit')
 d=data();g=d['g'];p=d['p']
 ids=(p==2)&d['hi'];groups=g[ids];cal=p==1
 Y=np.load(R/'bench.npz')['truth'].reshape(len(p),6,16,3).mean(2)
 assert abs(Y[:,-1]-d['y']).max()<1e-10
 cv=pd.read_csv(D/'calibration.csv').set_index(['method','seed','blocks'])
 stats=pd.read_csv(D/'detection.csv').query("phase=='late' and subset=='active'").set_index(['method','seed','blocks'])
 labs='bg N P T rampN rampP rampT endN endP endT'.split()
 rows=[];omit=[];diff=[];res={}
 for m in ['internal','outside','random','random_out','instant','reset','shared','bare','linear_specific','state','fixed']:
  hold={};each={}
  for seed in ([0] if m in ['linear_specific','state','fixed'] else range(440,445)):
   if seed:pr=np.load(R/f'{m}_{seed}.npz')['pred']
   elif m=='linear_specific':pr=np.load(R/'linear.npz')[m]
   else:pr=np.load('runs/s36_codex/physical.npz')[m][:,None]
   e=Y[:,-pr.shape[1]:]-pr
   for j in range(1,min(2,pr.shape[1])+1):
    val=e[:,-j:];a,b=cut(val[cal],g[cal]);limits=np.r_[a,b]
    z=calc(val[ids],(a,b),groups)
    dev=np.max(abs(z.mean(0)[:10]-stats.loc[(m,seed,j),labs].to_numpy(float)))
    dlim=np.max(abs(limits-cv.loc[(m,seed,j)].to_numpy(float)))
    assert max(dev,dlim)<1.e-8,(m,seed,j,dev,dlim)
    ca=calc(val[cal],(a,b),g[cal])[:,0].mean()
    assert ca<=.01000001
    rows.append([m,seed,j,dev,dlim,ca,*z.mean(0)[10:]])
    hold.setdefault(j,[]).append(z)
    if m=='internal':
     trials=[]
     for cg in np.unique(g[cal]):
      tr=cal&(g!=cg)
      trials.append(calc(val[ids],cut(val[tr],g[tr]),groups).mean(0))
     each.setdefault(j,[]).append(trials)
  for j,lst in hold.items():
   res[m,j]=np.mean(lst,axis=0)
  if m=='internal':
   for j,lst in each.items():
    v=np.mean(lst,axis=0)
    for i,lab in enumerate(labs):
     omit.append([j,lab,len(v),res[m,j][:,i].mean(),v[:,i].min(),v[:,i].max()])
 for name in ['internal','outside','shared','bare','linear_specific','random']:
  u=res[name,2]-res[name,1]
  pick=np.random.default_rng(44).integers(0,len(u),size=(5000,len(u)))
  for j,lab in enumerate(labs):
   v=u[:,j];diff.append([name,lab,len(v),v.mean(),*np.quantile(v[pick].mean(1),[.025,.975])])
 write('check_monitor',rows,'method seed blocks error limit_error cal_background speed pressure temperature multi')
 write('check_omit',omit,'blocks metric omissions reference smallest largest')
 write('two_minus_one',diff,'method metric groups delta lo hi')
 print(len(rows),'independent calibration and signed response checks')
if __name__=='__main__':main()

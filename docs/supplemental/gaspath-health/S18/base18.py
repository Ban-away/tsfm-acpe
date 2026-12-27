from base17 import *
from fine17 import windows
from diagnosis17 import average
from train17 import Common,torch,nn,F,scaled,inputs,emb
S17=R
D=Path('reports/s18_codex');R=Path('runs/s18_codex')
seeds=[42,123,789]
steps=[12,36,72,144,288]
parts={'long':jt,'early':I[te&(age>=301)&(age<minimum)&np.isin(s,gs)],'short':windows()[0],'all':I[te&(age>=301)]}
assert np.array_equal(np.sort(np.concatenate(list(parts.values())[:3])),parts['all'])
assert (s[parts['all']]==s[parts['all']-301]).all()
assert tm[fit].max()<tm[cal].min() and tm[cal].max()<tm[te].min()
def guard(name):
 f=(R/(name+'.lock')).open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return f
def save(name,data,cols):
 df=pd.DataFrame(data,columns=cols.split())
 assert df.notna().all().all() and len(df)>0
 f=D/(name+'.csv');tmp=f.with_suffix('.tmp');df.to_csv(tmp,index=False,float_format='%.9f');tmp.replace(f)
def shared():
 v=np.column_stack([x[q,1:],y[q,1:3],aux[q,1],aux[q,0],x[q,0]])
 assert np.isfinite(v).all()
 return average(v),hourly('none')
def get_base(k):
 f=R/f'base_{k}.npz'
 with np.load(f) as z:
  assert np.array_equal(z['idx'],I)
  return z['pred']
def estimates(k):
 pred=get_base(k)
 return average(pred)
def pairs(k,w,j):
 a,y0=shared()
 b=estimates(k);l=j-w
 assert (s[j]==s[l]).all() and (age[l]>=11).all()
 delta=a[j]-a[l];pred=b[j]-b[l]
 target=component(y0[j]-y0[l])[:,0]
 err=target-pred[:,0]
 # start and end enter context symmetrically
 ctx=(a[j,:3]+a[l,:3])/2
 feat=np.column_stack([ctx,delta[:,:3],delta[:,3:5]-pred[:,1:3],delta[:,5:7],delta[:,3:5]])
 return feat,err,target
def pool(k):
 a,y0=shared();b=estimates(k);out=[]
 for w in steps:
  j=I[fit&(age>=w+11)];l=j-w
  assert fit[l].all() and (s[l]==s[j]).all() and (s[l-11]==s[j]).all()
  delta=a[j]-a[l];pred=b[j]-b[l]
  ctx=(a[j,:3]+a[l,:3])/2
  feat=np.column_stack([ctx,delta[:,:3],delta[:,3:5]-pred[:,1:3],delta[:,5:7],delta[:,3:5]])
  err=component(y0[j]-y0[l])[:,0]-pred[:,0]
  out.append((j,feat,err))
 return out

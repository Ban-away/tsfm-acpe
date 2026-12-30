"""Paired evaluation of the locked readout and both three-seed aggregation rules."""
from finalize import *
from score48 import pair
from functools import lru_cache
import score48
score48.weights_for=lru_cache(None)(score48.weights_for)
def readout(a,out,k,b):
 z=s.apply(a,out,k,b)
 # Reconstruct without the solver or its predictor.
 for j in range(3):
  A,X=s.design(a,out,j,k)
  replay=A@b[j,:,1:55].T+np.einsum('nbd,bd->nb',X,b[j,:,55:])+b[j,:,0]
  assert abs(z[:,:,j]-replay).max()<1e-8
 return a['y']-z
def evaluate(tag,rows):
 d=s.old.sample(tag);i=s.select(d,tag)
 a=s.eval_data(d,i);g=a['g']
 long=d['p'][i]==2
 pw=d['x'][i,792:,0].mean(1)
 cases=[('first96',long,6),('active480',long&d['active'][i],30),('all480',long,30),
        ('up480',long&(pw>=60),30),('down480',long&(pw<=-60),30),('short480',~long,30)]
 def measure(z):
  out={}
  for c,m,b in cases:
   aa=s.old.by(abs(z[m,:b]).mean(1),g[m])
   out[c]=np.c_[aa,(aa/s.old.amp).mean(1)]
  return out
 def fixed(k):return readout(a,s.fixed_net(tag,i,k),k,s.readfit(k)['beta'])
 perf=measure(fixed(s.pre));families={}
 for label in ('original','tuned'):
  fam={};avg=0.
  for seed in seeds:
   k=key(seed)
   if label=='original':res=fixed(k)
   else:
    with np.load(R/f'{tag}_{seed}.npz') as q:
     assert np.array_equal(i,q['ix']) and str(q['signature'])==signature()
     res=readout(a,q['out'],k,get(seed)['beta'].numpy())
   avg+=res/3
   fam[k]=measure(res)
  fam['tcn_ensemble']=measure(avg)
  fam['tcn_mean']={c:np.mean([fam[key(seed)][c] for seed in seeds],axis=0) for c,*_ in cases}
  families[label]=fam
 ref=pd.read_csv(s.D/'effects.csv').set_index(['clock','condition','control'])
 for c,m,b in cases:
  count=len(perf[c])
  ind=np.random.default_rng(4601).integers(count,size=(5000,count))
  for k,prev in families['original'].items():
   tuned=families['tuned'][k][c]
   z=ref.loc[tag,c,k];orig=pair(perf[c][:,3],prev[c][:,3])
   assert int(z.windows)==m.sum() and int(z.groups)==count
   assert abs(np.array(orig)-z[['pretrained','baseline','reduction','delta','lo','hi','lower']].values).max()<1e-8
   for j,ch in enumerate(s.channels):
    for mode,x,y in [('pre_vs_tuned',perf[c][:,j],tuned[:,j]),('tuned_vs_old',tuned[:,j],prev[c][:,j])]:
     vals=pair(x,y)
     ci=np.percentile((x-y)[ind].mean(1),[2.5,97.5])
     assert abs(vals[4:6]-ci).max()<1e-8
     rows.append([tag,c,int(m.sum()),count,k,ch,mode,*vals])
if __name__=='__main__':
 assert (R/'sealed').read_text()==signature()
 s.frozen(True)
 rows=[]
 for tag in s.tags:evaluate(tag,rows)
 df=pd.DataFrame(rows,columns='clock condition windows groups control channel comparison left right reduction delta lo hi lower'.split())
 assert len(df)==480
 write('effects',df)
 print(df[(df.channel=='joint') & df.condition.isin(s.primary) & (df.control=='tcn_ensemble')].to_string(index=False))

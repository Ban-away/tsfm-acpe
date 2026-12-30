"""Read once after sealing. No model selection on late windows."""
from linear import *
import score48
from functools import lru_cache
score48.weights_for=lru_cache(None)(score48.weights_for)
def evaluate(tag,rows):
 d=s.old.sample(tag);i=s.select(d,tag);a=s.eval_data(d,i)
 assert not set(a['g'])&set(s.fitted_data()['g'])
 assert np.array_equal(a['h'],d['x'][i,:320,1:]-d['driver'][i,:320])
 g=a['g'];net=s.fixed_net(tag,i,s.pre)
 y=a['y']
 r={'T':y-s.apply(a,net,s.pre,s.readfit(s.pre)['beta']),
    'tail':y-s.apply(a,None,'tail',s.old_beta('tail'))}
 for key,p in models().items():
  q=fetch(p)['q'];xn=net if key=='LT' else None
  z=infer(a,xn,q)
  for j in range(3):
   A,X=design(a,xn,j)
   alt=np.einsum('ni,bi->nb',A,q[j,:,1:359])+np.sum(X*q[j,None,:,359:],2)+q[j,None,:,0]
   assert abs(alt-z[:,:,j]).max()<1e-8
  r[key]=y-z
 long=d['p'][i]==2
 pw=d['x'][i,792:,0].mean(1)
 cases=[('first96',long,6),('active480',long&d['active'][i],30),('all480',long,30),
        ('up480',long&(pw>=60),30),('down480',long&(pw<=-60),30),('short480',~long,30)]
 old=pd.read_csv(s.D/'effects.csv').set_index(['clock','condition','control'])
 for case,m,B in cases:
  values={}
  for name,res in r.items():
   aa=s.old.by(abs(res[m,:B]).mean(1),g[m])
   values[name]=np.c_[aa,(aa/s.old.amp).mean(1)]
  n=len(aa)
  v=old.loc[tag,case,'tail']
  assert n==v.groups and m.sum()==v.windows
  ref=score48.pair(values['T'][:,3],values['tail'][:,3])
  assert abs(np.array(ref)-v[['pretrained','baseline','reduction','delta','lo','hi','lower']].values).max()<1e-8
  draws=np.random.default_rng(4601).integers(n,size=(5000,n))
  for left,right in [('T','L0'),('T','L'),('LT','L'),('L','tail')]:
   for j,ch in enumerate(s.channels):
    x=values[left][:,j];z=values[right][:,j]
    out=score48.pair(x,z)
    assert abs(np.percentile((x-z)[draws].mean(1),[2.5,97.5])-out[4:6]).max()<1e-8
    rows.append([tag,case,int(m.sum()),n,left,right,ch,*out])
if __name__=='__main__':
 assert __debug__ and seal()==(R/'seal').read_text()
 s.frozen(True)
 rows=[]
 for t in s.tags:evaluate(t,rows)
 assert len(rows)==192 and seal()==(R/'seal').read_text()
 export('effects',rows,'clock condition windows groups left right channel candidate baseline reduction delta lo hi lower')

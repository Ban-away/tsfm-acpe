"""Independent S8 audit of cached predictions and segment weighting."""
from common5 import *
import torch
D=Path('reports/s8_codex'); R=Path('runs/s8_codex')
t1,t2=np.load(O/'selected.npz')['cuts'][1:3]
m=(first>=t1)&(last<t2);e=first>=t2
a=I[m|e]
assert not np.intersect1d(s[m],s[e]).size
assert np.all(np.diff(tm[a])>0)
assert len(a)==158891 and len(np.unique(s[e]))==38
# Direct time differences using consecutive predicted timestamps wherever possible.
v=y[q[e]]-y[q[e]-5];g=s[e]
same=g[1:]==g[:-1]
assert np.all(np.diff(q[e])[same]==5)
assert np.allclose(v[1:][same],np.diff(y[q[e]],axis=0)[same])
counts=np.unique(g,return_inverse=True,return_counts=True)
w=1/counts[2][counts[1]]/len(counts[0])
out=[];weights=[]
for f in sorted(R.glob('*.npz')):
 with np.load(f) as z:
  size=f.name.split('_')[0];name=z['kind'].item();seed=z['seed'].item()
  assert np.array_equal(a,z['idx'])
  pred=z['pred'][e[a]]
  sig=z['sig'].item()
 assert f.stem==f'{size}_{name}_{seed}'
 if name!='ridge':
  ck=torch.load(f.with_suffix('.pt'),map_location='cpu',weights_only=True)
  assert ck['sig']==sig and ck['kind']==name and ck['seed']==seed
  net=ck['net']
  assert all(torch.isfinite(b).all() for b in net.values())
  if name.endswith(('_branch','_split')):
   # Characterize whether branch-specific query adjustments remain negligible.
   b=net['bias'];u=net['offset']
   weights.append([size,name,seed,(b.max(0).values-b.min(0).values).abs().mean().item(),(u.max(0).values-u.min(0).values).abs().mean().item()])
 err=w@abs(v-pred)
 out.append([size,name,seed,*err[:3],err[3:].mean()])
a=pd.DataFrame(out,columns='size model seed temperature speed pressure local'.split())
assert len(a)==56
ref=pd.read_csv(D/'mae.csv').query("history=='all' and period=='late' and model!='persistence'").set_index(['size','model'])
z=a.groupby(['size','model'])[['temperature','speed','pressure','local']].mean()
assert (z-ref[z.columns]).abs().max().max()<1e-7
a.to_csv(D/'seed_audit.csv',index=False,float_format='%.9f')
print('verified all 54 checkpoints, predictions and segment means, max diff', (z-ref[z.columns]).abs().max().max())

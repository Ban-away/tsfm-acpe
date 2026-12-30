"""Export aggregate tables from frozen folds. No model fitting."""
from state62 import *
import csv
def emit(name,fields,rows):
 p=D/(name+'.csv')
 with p.open('x',newline='') as f:
  w=csv.writer(f,lineterminator='\n')
  w.writerow(fields.split());w.writerows(rows)
assert __debug__
audit=[];tuning=[];seg=[];seen=set()
for held in pairs+[(k,) for k in range(4)]:
 a=get(held)
 assert set(a['fold'])==set(held)
 assert np.isfinite(a['audit']).all()
 audit.append(['held'+key(held),len(a['g']),len(set(a['g'])),*a['audit']])
 if len(held)>1:continue
 k=held[0]
 ids,score=tune(k)
 assert np.array_equal(a['ids'],ids) and np.allclose(score,a['score'],rtol=0,atol=1e-12)
 for i,m in enumerate(models[1:]):
  for j,w in enumerate(grid):tuning.append([k,m,w,score[i,j],int(j==ids[i])])
 g=a['g'];assert not seen&set(g);seen.update(g)
 loss=groups(abs(a['errors']),g)
 assert np.isfinite(loss).all()
 for l,r in enumerate(loss):
  for m,z in zip(models,r):seg.append([k,l,m,*z])
assert len(seen)==27
emit('audit','split held_windows held_segments tau map_segments fit_segments fit_windows state_error projection_error ratio4 ratio16 ratio64 ratio256 min_gap_seconds',audit)
emit('selection','fold model penalty mae chosen',tuning)
emit('segment_losses','fold ordinal model block1 block2 block3 block4 block5 block6',seg)

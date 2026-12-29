"""Warm the pending TCN checkpoints while the original worker completes seed 42 fold 0."""
import learner47 as base
from learner47 import *
from math47 import shifted
def main():
 assert_ready()
 lk=lock('stage')
 t=pd.read_csv(D/'timing.csv')
 passed=t[t.variant==2]
 assert len(passed)==2 and passed.forward_error.max()<1e-5 and passed.gradient_error.max()<1e-6
 class SameTCN(TCN):
  forward=shifted
 d=sample('original')
 p=d['p'];g=d['g'];train=p==0
 rows=[]
 tic=time.monotonic()
 for seed in seeds:
  for k in range(5):
   if k==0 and seed==42:continue
   label='tcn'+str(seed)+'_fold'+str(k);dp=R/(label+'.pt')
   if dp.exists():
    val=torch.load(dp,weights_only=True,map_location='cpu')
    assert val['source']==sig(base.__file__,D/'protocol.md')
    rows.append([seed,k,*val['loss'],int('alternate' in val)]);continue
   if k<4:
    fc=np.load(R/f'fold{k}.npz');t=fc['train']
    x=fc['history'];y=fc['target']
   else:
    t=np.flatnonzero(train);x=d['x'][t,:320,1:]-d['driver'][t,:320]
    y=(d['x'][t,320:,1:]-d['driver'][t,320:]).reshape(len(t),30,16,3).mean(2)
   net,initial,final=learn(SameTCN,seed,k,x,y,g[t])
   obj={'state':net.state_dict(),'source':sig(base.__file__,D/'protocol.md'),'loss':[initial,final],
        'alternate':sig(__file__,D/'math47.py')}
   tmp=dp.with_suffix('.stage')
   torch.save(obj,tmp)
   assert not dp.exists()
   tmp.replace(dp)
   rows.append([seed,k,initial,final,1])
   print(seed,k,round(initial,5),round(final,5),round(time.monotonic()-tic),flush=True)
 write('stage',rows,'seed fold loss0 loss20 equivalent_form')
if __name__=='__main__':main()

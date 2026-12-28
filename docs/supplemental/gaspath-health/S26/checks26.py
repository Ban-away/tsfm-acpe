"""Independent checks for alignment, historical duplicates, perturbation propagation and background."""
from common26 import *
def verify():
 guard=lock('checks')
 a=data();d=np.load(R/'aligned.npz')
 orig=Path('runs/s23_codex')
 z=np.load(orig/'events.npz');act=np.load(orig/'actual.npz')
 t=d['t'];g=d['g'];f=d['f'];rows=[]
 def check(n,v,tol=0):
  assert v<=tol,(n,v,tol)
  rows.append([n,v,tol])
 check('duplicates',len(t)-len(np.unique(t)))
 check('segment_overlap',sum(len(set(g[f==p])) for p in (0,1,2))-len(set(g)))
 check('actual_matches_disagreement',abs(len(np.intersect1d(t,act['t']))-140))
 _,i,j=np.intersect1d(t,z['t'],return_indices=True)
 assert not len(np.intersect1d(act['t'],t[i]))
 check('additional_event_windows',len(i),2)
 check('historical_input',np.max(abs(d['w'][i,:,1:]-z['w'][j,:,1:])),1.e-8)
 for method in ('power','triple'):
  o=np.load(orig/(method+'.npz'))['values']
  for k in (2,6):
   out=np.empty((len(t),11))
   for worker in (0,1):
    v=np.load(R/(method+str(k)+'_'+str(worker)+'.npz'))
    out[worker::2]=v['v']
   check(method+str(k)+'_old_output',np.max(abs(out[i]-o[j,k-1])),.002)
 L=np.load(R/'reference.npz');q=L['j'];w=L['W']
 check('recent_bound',np.abs(w[:,::-1].cumsum(1)).max(),.20001)
 replay=np.load(S/'trials.npz');ph=replay['p'];ix=replay['j'];pos=np.searchsorted(q,ix)
 for name in ('bounded','transport'):
  worst=0.
  for h in np.flatnonzero(replay['a'][:,2]==72):
   start,n,_,group,_=replay['a'][h];r=pos[replay['k']==h];prev=r[:,None]+np.arange(-48,0)
   assert np.all(q[r]==start+np.arange(n)) and np.all(a['grp'][q[prev]]==group)
   response=np.zeros(len(q));response[r]=2*np.r_[np.minimum((np.arange(n-48)+.5)/144,1.),np.zeros(48)]
   direct=response[r]-(w[r]*response[prev]).sum(1)
   history=ph[replay['k']==h];batch=2*(history[:,-1]-(w[r]*history[:,:-1]).sum(1))
   worst=max(worst,abs(direct-batch).max())
  check(name+'_gain',worst,1.e-7)
 e=pd.read_csv(D/'replay.csv')
 check('impossible_direction',np.maximum(e.directional-e.additional,0).max())
 check('impossible_both',np.maximum(e.simultaneous-e.directional,0).max())
 check('offset_removed',e.loc[(e.event=='existing')&~e.method.isin(['cross','external']),'additional'].max())
 check('level_absent',e.loc[(e.event=='plateau')&e.method.isin(['short','basic_short']),'additional'].max())
 check('budget_violation',pd.read_csv(D/'background.csv').query("stratum=='cal'").balanced.max(),.0100001)
 write('checks',rows,'check observed limit')
 print('COMPLETE checks')
if __name__=='__main__':verify()

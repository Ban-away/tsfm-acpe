from common5 import *
import hashlib,fcntl
D=Path('reports/s9_codex'); R=Path('runs/s9_codex')
prev=Path('runs/s8_codex')
cuts=np.load(O/'selected.npz')['cuts']
fit=last<cuts[1];cal=(first>=cuts[1])&(last<cuts[2]);te=first>=cuts[2]
assert np.all(fit|cal|te) and [fit.sum(),cal.sum(),te.sum()]==[63244,49262,109629]
ev=I[cal|te]
age=np.zeros(n,int)
for j in np.split(I,np.where(s[1:]!=s[:-1])[0]+1):
 assert (np.diff(tm[j])==5).all() and (np.diff(q[j])==5).all()
 age[j]=np.arange(len(j))
ws=[6,36,144,288]
for w in ws:
 j=I[age>=w];assert (s[j-w]==s[j]).all() and (tm[j]-tm[j-w]==5*w).all()
unit,count=np.unique(s[fit],return_counts=True)
rng=np.random.default_rng(9071)
a=np.stack([rng.permutation(v)[:4] for v in np.array_split(unit[np.argsort(count,kind='stable')],20)]).T
assert np.unique(a).size==80
groups={f'g{i}':fit&np.isin(s,t) for i,t in enumerate(a)}
groups['all']=fit;groups['old']=fit&np.isin(s,unit[:20])
def identities():
 rows=[]
 for g,m in groups.items():
  for w in [0,*ws]:
   ids=I[m&(age>=w)]
   assert len(ids)>0 and m[ids-w].all()
   rows.append([g,w*5,len(ids),len(np.unique(s[ids])),(tag[ids]==1).mean(),(tag[ids]==-1).mean()])
 return pd.DataFrame(rows,columns='set minutes points segments up down'.split())
def lock(name):
 z=(R/(name+'.lock')).open('a');fcntl.flock(z,fcntl.LOCK_EX|fcntl.LOCK_NB);return z
def jobs():
 for g in groups:
  for stage in ['short','direct']:
   for kind in ['pre','rand1','rand2','rand3','raw']:
    if g=='old' and (stage=='direct' or kind not in ['rand2','rand3']): continue
    if g=='all' and stage=='short':continue
    for sd in [42,123,789]:yield g,stage,kind,sd
def key(t):return '_'.join(map(str,t))
if __name__=='__main__':
 t=identities();print(t.round(3));t.to_csv(D/'support.csv',index=False,float_format='%.6f')
 assert len(set(map(key,jobs())))==141

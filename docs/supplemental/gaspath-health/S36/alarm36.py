from common36 import *
def groups(d):
 for k in (1,2,3,4):
  mask=d['p']==k
  for sub,z in [('all',mask),('active',mask&d['hi']),('ordinary',mask&~d['hi'])]:
   yield k,sub,z
  if k==4:
   yield k,'disjoint',mask&~d['overlap']
   yield k,'disjoint_active',mask&~d['overlap']&d['hi']
def q99(z,w):
 i=np.argsort(z);return z[i[np.searchsorted(w[i].cumsum(),.99-1.e-12)]]
def limit(z,g):
 w=weights(g)
 lim=np.array([q99(abs(v),w) for v in z.T])
 joint=q99(np.max(abs(z)/lim,axis=1),w)
 assert min(lim)>0 and joint>=1-1.e-10
 return lim,joint
def events(r,s,lim,joint):
 z=r/s/lim
 bad=(abs(z)>joint);bg=bad.any(1)
 amps=np.array([20.,5.,1.])
 def hit(v):
  a=v*amps/s/lim
  return ((z+a>joint)*.5+(-z+a>joint)*.5)*(~bg[:,None])
 return np.c_[bg,bad,hit(1.),hit(.5),hit(2.),s*lim*joint]
def evaluate(out,label):
 d=data();g=d['g'];p=d['p'];cal=p==1
 scales=dict(np.load(R/'scales.npz'));rows=[];cuts=[];checks=[]
 prior=pd.read_csv('reports/s35_codex/scores.csv').set_index(['method','phase'])
 buckets=list(groups(d))
 idx={(k,sub):weights(g[j]) for k,sub,j in buckets}
 for name,v in out.items():
  r=d['y']-v
  for rule,s in scales.items():
   lim,joint=limit(r[cal]/s[cal],g[cal]);cuts.append([name,rule,*lim,joint])
   for k,sub,j in buckets:
    if name.startswith('s35_') and k==4:continue
    w=idx[k,sub]
    a=events(r[j],s[j],lim,joint)
    vals=w@a
    if k==1 and sub=='all':assert vals[0]<=.0100001
    if sub=='all' and name.startswith('s35_') and rule=='fixed':
     assert abs(prior.loc[(name[4:],k),'joint_bg']-vals[0])<1.e-8
    error=w@abs(r[j])
    rows.append([name,rule,k,sub,j.sum(),len(set(g[j])),*error,*vals])
    checks.append([name,rule,k,sub,j.sum(),int(a[:,0].sum()),*a.mean(0)[:7],*abs(r[j]).mean(0)])
 cols='bg speed_bg pressure_bg temp_bg speed_hit pressure_hit temp_hit'
 write(label+'_cut',cuts,'method rule speed pressure temperature joint')
 write(label+'_result',rows,'method rule phase subset n groups speed pressure temperature '+cols+' speed_half pressure_half temp_half speed_double pressure_double temp_double speed_limit pressure_limit temp_limit')
 write(label+'_pooled',checks,'method rule phase subset n alarms '+cols+' speed pressure temperature')
 print(label,len(rows))
if __name__=='__main__':
 guard=lock('alarms')
 evaluate(dict(np.load(R/'physical.npz')),'physical')

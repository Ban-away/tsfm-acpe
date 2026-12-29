"""Recalibration sensitivity on a common regressor and matched segments."""
from common36 import *
from alarm36 import groups,events,limit
def main():
 h=lock('scale')
 d=data();r=d['y']-np.load(R/'physical.npz')['state']
 g=d['g'];p=d['p'];c=p==1
 s=np.load(R/'scales.npz')['condition']
 labels='bg speed_hit pressure_hit temp_hit temp_double'
 def results(j,sc,cut):
  b=events(r[j],sc[j],*cut)
  return b[:,[0,4,5,6,12,15]]
 rows=[];loo=[];diag=[];ci=[]
 for e in [0,.25,.5,.75,1]:
  u=s**e;cut=limit(r[c]/u[c],g[c])
  for phase,sub,j in groups(d):
   if sub not in ('active','all'):continue
   a=results(j,u,cut);z=by(a,g[j])
   if e in (0,1):
    src=pd.read_csv(D/'physical_result.csv')
    baseline=src[(src.method=='state')&(src.rule==('fixed' if e==0 else 'condition'))&(src.phase==phase)&(src.subset==sub)]
    assert len(baseline)==1 and np.allclose(z.mean(0),baseline[(labels+' temp_limit').split()].to_numpy()[0],atol=1.e-8)
   rows.append([e,phase,sub,len(z),*z.mean(0)])
  if e not in (0,1):continue
  for phase in (2,3,4):
   j=(p==phase)&d['hi']
   a=[]
   for k in np.unique(g[c]):
    f=c&(g!=k)
    a.append(weights(g[j])@results(j,u,limit(r[f]/u[f],g[f])))
   for metric,vec in zip((labels+' temp_limit').split(),np.array(a).T):
    loo.append([int(e),phase,metric,vec.min(),np.median(vec),vec.max()])
 for phase in (0,1,2,3,4):
  m=(p==phase)&d['hi'];f=np.load(R/'net0.npz')
  ref=f['hold'][m,2,-1];path=f['native'][m,2,-1];alt=f['k16'][m,2,-1]
  diag.append([phase,len(ref),*np.median(abs(np.c_[d['y'][m,2],path-ref,alt-path]),axis=0)])
 write('impact',diag,'phase n actual load_difference kernel_shift')
 write('exponents',rows,'power phase subset groups '+labels+' temp_limit')
 write('jackknife',loo,'power phase metric low median high')
 # Empirical weighted upper quantile from group multiplicities, no duplicated rows stored.
 cg,ix,counts=np.unique(g[c],return_inverse=True,return_counts=True)
 rng=np.random.default_rng(202637);n=2000
 C=rng.multinomial(len(cg),np.ones(len(cg))/len(cg),n)
 rules=[np.ones_like(s),s];cuts=[]
 for a in rules:
  x=np.abs(r[c]/a[c]);idx=[np.argsort(t) for t in x.T];u=[]
  for rate in C:
   w=rate[ix]/counts[ix]/len(cg)
   t=np.array([x[z[np.searchsorted(np.cumsum(w[z]),.99-1.e-12)],k] for k,z in enumerate(idx)])
   v=np.max(x/t,axis=1);z=np.argsort(v)
   joint=v[z[np.searchsorted(np.cumsum(w[z]),.99-1.e-12)]]
   u.append((t,joint))
  cuts.append(u)
 for phase in (2,3,4):
  j=(p==phase)&d['hi']
  ug,idx,num=np.unique(g[j],return_inverse=True,return_counts=True)
  W=rng.multinomial(len(ug),np.ones(len(ug))/len(ug),n)[:,idx]/num[idx]/len(ug)
  delta=[]
  for t,w in enumerate(W):
   delta.append(w@(results(j,s,cuts[1][t])-results(j,rules[0],cuts[0][t])))
  obs=weights(g[j])@(results(j,s,limit(r[c]/s[c],g[c]))-results(j,rules[0],limit(r[c],g[c])))
  for k,label in enumerate(labels.split()):
   ci.append([phase,label,len(ug),n,obs[k],*np.quantile(np.array(delta)[:,k],[.025,.975])])
 write('scale_interval',ci,'phase metric groups replicates delta low high')
 print('ok')
if __name__=='__main__':main()

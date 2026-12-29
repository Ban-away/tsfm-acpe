from common36 import *
from alarm36 import limit,groups
def measure(r,b,s,z,cal,g):
 factors=np.array(z)
 m=np.concatenate([(r-e*b)/s for e in factors],1)
 lim,joint=limit(m[cal],g[cal])
 a=m/lim
 quiet=(abs(a)<=joint).all(1)
 hits=[~quiet]
 for main,early in [(1,0),(1,1),(88/96,72/96)]:
  gain=main-early*factors
  denom=np.tile(s,(1,len(z)))*lim
  delta=(gain[:,None]*np.array([20.,5.,1.])).reshape(1,-1)/denom
  v=np.mean([((sign*a+delta)>joint).reshape(len(a),len(z),3).any(1)&quiet[:,None] for sign in [-1.,1.]],0)
  hits.extend(v.T)
 # Reconstruct both residual series after perturbation, independently of the direct formula.
 for j,amp in enumerate([20,5,1]):
  for k,(last,previous) in enumerate([(1,0),(1,1),(88/96,72/96)]):
   u=[]
   for sign in (-1.,1.):
    changed=sign*np.stack([((r[:,j]+sign*amp*last)-f*(b[:,j]+sign*amp*previous))/s[:,j] for f in factors],1)/lim[j::3]
    # Exact cancellation when the same offset has already entered both blocks.
    flat=last-previous*factors==0
    if flat.any():
     exact=sign*a[:,j::3][:,flat]
     assert np.max(abs(changed[:,flat]-exact))<1e-10
     changed[:,flat]=exact
    u.append(quiet&(changed>joint).any(1))
   assert np.array_equal(np.mean(u,0),hits[1+3*k+j])
 return np.stack(hits,1)
def main():
 h=lock('local')
 d=data();g=d['g'];p=d['p'];cal=p==1
 ref=d['y']-np.load(R/'physical.npz')['state']
 b=np.load(R/'previous.npz')['residual']
 scales=dict(np.load(R/'scales.npz'))
 labels='bg step_N step_P step_T hold_N hold_P hold_T ramp_N ramp_P ramp_T'
 rows=[];pooled=[];contrasts=[];pred={}
 main=pd.read_csv(D/'physical_result.csv')
 for name,factors in [('level',[0]),('half',[.5]),('diff',[1]),('joint',[0,1])]:
  for rule in ['fixed','condition']:
   v=measure(ref,b,scales[rule],factors,cal,g)
   pred[(name,rule)]=v
   assert weights(g[cal])@v[cal,0]<=.0100001
   if name=='diff':assert v[:,4:7].max()==0
   for phase,sub,j in groups(d):
    gp=g[j];val=by(v[j],gp)
    if name=='level':
     a=main[(main.method=='state')&(main.rule==rule)&(main.phase==phase)&(main.subset==sub)]
     assert np.allclose(a[['bg','speed_hit','pressure_hit','temp_hit']].to_numpy()[0],val.mean(0)[:4],atol=1.e-9,rtol=0)
    rows.append([name,rule,phase,sub,len(gp),len(val),*val.mean(0)])
    pooled.append([name,rule,phase,sub,len(gp),len(val),*v[j].mean(0)])
    if name!='joint':continue
    delta=by(v[j]-pred['level',rule][j],gp)
    idx=np.random.default_rng(202638).integers(len(val),size=(5000,len(val)))
    lo,hi=np.quantile(delta[idx].mean(1),[.025,.975],axis=0)
    for i,metric in enumerate(labels.split()):
     contrasts.append([rule,phase,sub,metric,len(gp),len(val),delta[:,i].mean(),lo[i],hi[i]])
 for key,a in [('local',rows),('local_pooled',pooled)]:
  write(key,a,'method rule phase subset n groups '+labels)
 write('local_delta',contrasts,'rule phase subset metric n groups delta low high')
 print('local checks',len(rows))
if __name__=='__main__':main()

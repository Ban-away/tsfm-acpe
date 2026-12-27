from monitor12 import *
def autoreg():
 cand={}
 # Pooled standardized lag regression for the local contrasts. Tune only on calibration.
 for k,z in zip(['common','local'],parts(temp[:,:128]-anchor)):
  n,L,q=z.shape
  target=parts(y)[0 if k=='common' else 1]
  scale=np.sqrt(np.mean(z**2,axis=1,keepdims=True)+.01**2)
  ans=[]
  for width in [16,128]:
   x=(z/scale).reshape(n,width,-1,q).mean(2).transpose(0,2,1)/np.sqrt(width)
   b=x[tr].reshape(-1,width)
   gram=b.T*np.repeat(weights(g[tr])/q,q)
   response=(target/scale).transpose(0,2,1)[tr].reshape(-1,8)
   for lam in [1e-5,1e-3,.01,.1,1]:
    result=(x@np.linalg.solve(gram@b+lam*np.eye(width),gram@response)).transpose(0,2,1)*scale
    if k=='local':result-=result.mean(2,keepdims=True)
    ans.append(result)
  cand[k]=min(ans,key=lambda v:avg(abs(target[ca]-v[ca]).mean((1,2)),g[ca]))
 return cand['common']+cand['local']
def conditional():
 # Endpoint features are observed at the end of each 16-s interval.
 x=inputs(w)[:,:,:3]
 x=np.concatenate([x,((w[:,:,6:7]+w[:,:,7:8])/2)],2)
 z=x.reshape(len(w),16,16,4).mean(2)
 f=np.concatenate([z[:,8-j:16-j]-x[:,120:128].mean(1,keepdims=True) for j in [0,1,2,4,8]],2)
 mu=f[tr].mean((0,1));sd=f[tr].std((0,1)).clip(.001)
 f=np.clip((f-mu)/sd,-10,10)/np.sqrt(f.shape[2])
 f=np.concatenate([np.ones_like(f[:,:,:1]),f],2)
 v=f[tr].reshape(-1,f.shape[2])
 b=v.T*np.repeat(weights(g[tr])/8,8)
 return f@np.linalg.solve(b@v+.001*np.eye(f.shape[2]),b@parts(y)[0][tr].reshape(-1,1))
def newpred():
 p=dict(np.load(R/'pred.npz'))
 z={k:p[k] for k in ['persistence','mean128','0_raw','0_full','0_isolated','0_uni','ridge_split','0_directed']}
 z['pooled']=autoreg()
 c=conditional()
 for k in ['mean128','persistence','0_isolated','pooled']:
  z['conditional_'+k]=c+parts(z[k])[1]
 for k in range(1,4):z['random'+str(k)]=agg(np.load(R/f'challenge{k}_isolated.npz')['out'])
 return z
def test():
 z=newpred()
 atomic(R/'strong.npz',**z)
 er=[];scores=[];pairs=[];metrics={}
 for k,p in z.items():
  r=y-p;c,l=parts(r)
  b=by(abs(r[te]).mean((1,2)),g[te])
  e=b-by(abs(y[te]-z['0_isolated'][te]).mean((1,2)),g[te])
  lo,hi=np.quantile(np.random.default_rng(42).choice(e,(5000,len(e))).mean(1),[.025,.975])
  er.append([k,avg(abs(c[te]).mean((1,2)),g[te]),avg(abs(l[te]).mean((1,2)),g[te]),b.mean(),sum(e>0),lo,hi])
  for rule in ['confirmed','terminal']:
   loc,scale,p0,cut=reference(r,'median')
   def calc(q):
    u=decompose(q,'median')
    if rule=='terminal':
     # Fixed last 32 s mean. No fitted injection template or injected sign given.
     return (u[...,-2:,:].mean(-2,keepdims=True)-offset)/sigma
    return confirm((u-loc)/scale)
   if rule=='terminal':
    a=decompose(r[tr],'median')[:,-2:].mean(1)
    offset=np.median(a,0)
    sigma=np.maximum(.02,1.4826*np.median(abs(a-offset),0))
    p0=abs(calc(r)).max((1,2));cut=threshold(p0[ca],g[ca])
   bg=p0[te]>cut
   for kind,amp,delta,truth in perturb():
    if amp!=1 and rule=='confirmed':continue
    for shape in (['linear','delayed','step'] if amp==1 and rule=='terminal' else ['linear']):
     change=delta
     if shape!='linear':
      age=np.arange(1,129)
      factor=np.clip((age-64)/64,0,1) if shape=='delayed' else (age>64).astype(float)
      change=delta[:,0:1]*128/8.5*factor.reshape(8,16).mean(1)[None,:,None]
     ok,al=score(calc(r[None,te]+change[:,None]),truth,cut,~bg)
     vals=by(ok.mean(0),g[te])
     metrics[k,rule,shape,kind,amp]=vals
     scores.append([k,rule,shape,kind,amp,cut,avg((p0[ca]>cut).astype(float),g[ca]),avg(bg.astype(float),g[te]),avg(al.mean(0),g[te]),vals.mean()])
 for (k,rule,shape,kind,amp),v in metrics.items():
  for base in ['mean128','0_raw','0_isolated','pooled']:
   d=v-metrics[base,rule,shape,kind,amp]
   lo,hi=np.quantile(np.random.default_rng(42).choice(d,(5000,len(d))).mean(1),[.025,.975])
   pairs.append([k,rule,shape,kind,amp,base,d.mean(),lo,hi])
 for nm,rec,cols in [('strong',er,'method common local probe isolated_better low high'),('terminal',scores,'method rule shape kind amp threshold cal_bg background any_new exact_new'),('terminal_pairs',pairs,'method rule shape kind amp reference delta low high')]:
  a=pd.DataFrame(rec,columns=cols.split())
  a.to_csv(D/(nm+'.csv'),index=False,float_format='%.8f')
  if nm=='strong':print(a.round(5).to_string(index=False))
  if nm=='terminal':print(a.query("amp==1 and shape=='linear' and rule=='terminal'").pivot(index=['method','background'],columns='kind',values='exact_new').round(4).to_string())
if __name__=='__main__':test()

from base35 import *
columns=['speed','pressure','temperature']
def quantile(x,w):
 i=np.argsort(x)
 return x[i[np.argmax(w[i].cumsum()>=.99-1e-12)]]
def complete(d):
 g=d['g'];p=d['p'];fitmask=p==0
 pred=dict(np.load(R/'base.npz'));modes=['tcn','gru','a4','random','bare']
 seedrows=[]
 for mode in modes:
  for variant in ['raw','res']:
   group=[]
   for seed in [42,123,789]:
    trial=np.load(R/f'{mode}_{variant}_{seed}.npz')['pred']
    group.append(trial)
    for k in (1,2,3):
     ix=p==k;seedrows.append([mode,variant,seed,k,*by(abs(d['y'][ix]-trial[ix]),g[ix]).mean(0)])
   pred[mode+'_'+variant]=np.mean(group,0)
 write('seeds',seedrows,'method task seed phase speed pressure temperature')
 old=Path('runs/s34_codex');a=np.load(old/'sample.npz');k=a['p']<3
 assert np.array_equal(a['g'][k],g[p<3])
 assert np.allclose(a['y'][k],d['y'][p<3,2])
 B=features(d['x'].astype(float),fitmask)['free']
 # One common linear readout, frozen thermal features. Base remains identical across backbones.
 for key,prefix in enumerate(['','random_']):
  oldcache=np.load(old/f'thermal{key}.npz');newcache=np.load(R/f'extra{key}.npz')
  def channel(name):return np.vstack([oldcache[name][k],newcache[name]]).astype(float)
  prior=np.c_[B,channel('prior')]
  for tag in ['prior','decay','whole','split','scaled']:
   u=prior if tag=='prior' else np.c_[prior,channel(tag)]
   pred[prefix+tag]=fit(u,d)
 assert all(u.shape==d['y'].shape and np.isfinite(u).all() for u in pred.values())
 return pred
def evaluate(d,pred):
 p=d['p'];g=d['g'];dp=d['dp'];y=d['y']
 cal=p==1;wt=weights(g[cal]);thin=np.load(R/'thin.npz')['thin']
 cuts=[];scores=[];moving=[];probe=[];pair=[];archive={}
 sizes=np.array([20.,5.,1.])
 for k,v in pred.items():
  r=y-v
  threshold=np.array([quantile(abs(a),wt) for a in r[cal].T])
  joint=quantile((abs(r[cal])/threshold).max(1),wt)
  assert (threshold>0).all() and joint>=1-1.e-10
  cuts.append([k,*threshold,joint])
  archive[k]={}
  for period in (1,2,3):
   for kind,rule in [('all',p>=0),('thin',thin),('moving',abs(dp)>=60),('up',dp>=60),('down',dp<=-60),('quiet',abs(dp)<60)]:
    sel=(p==period)&rule;gp=g[sel];n=len(set(gp));w=weights(gp)
    a=r[sel];M=by(abs(a),gp)
    moving.append([k,period,kind,len(gp),n,*M.mean(0)])
    if kind!='all':continue
    exceed=abs(a)>threshold;any0=exceed.any(1)
    any1=(abs(a)/threshold).max(1)>joint
    bg=by(np.c_[exceed,any0,any1],gp)
    if period==1:assert max(bg.mean(0)[[0,1,2,4]])<=.0100001
    scores.append([k,period,len(gp),n,*M.mean(0),*bg.mean(0)])
    core=[M,bg]
    for scale in [.5,1,2]:
     for budget,limit,silent in [('channel',threshold,~exceed),('family',threshold*joint,(~any1)[:,None])]:
      hits=np.mean([silent&((s*a+scale*sizes)/threshold>(joint if budget=="family" else 1.)) for s in (-1,1)],0)
      values=by(hits,gp)
      probe.append([k,period,scale,budget,*values.mean(0)])
      if scale==1:core.append(values)
    archive[k][period]=np.column_stack(core)
 names=[f'{s}_mae' for s in columns]+[s+'_bg' for s in columns]+['any_bg','joint_bg']+[s+'_hit' for s in columns]+[s+'_joint' for s in columns]
 for period in (2,3):
  n=archive['time5'][period].shape[0]
  idx=np.random.default_rng(202635).integers(n,size=(5000,n))
  for k in archive:
   for c in ['time5','fir','free','slow','prior','whole','random_split','a4_res','tcn_res','gru_res']:
    if k==c:continue
    diff=archive[k][period]-archive[c][period]
    lo,hi=np.quantile(diff[idx].mean(1),[.025,.975],axis=0)
    for j,label in enumerate(names):
     pair.append([period,k,c,label,n,int((diff[:,j]<0).sum()),diff[:,j].mean(),lo[j],hi[j]])
 write('limits',cuts,'method speed pressure temperature joint_factor')
 write('scores',scores,'method phase windows groups speed pressure temperature speed_bg pressure_bg temperature_bg any_bg joint_bg')
 write('strata',moving,'method phase subset windows groups speed pressure temperature')
 write('probes',probe,'method phase multiplier budget speed pressure temperature')
 write('pairs',pair,'phase method control metric groups lower delta low high')
if __name__=='__main__':
 guard=lock('scores')
 d=data()
 if (R/'predictions.npz').exists():out=dict(np.load(R/'predictions.npz'))
 else:out=complete(d);save('predictions',**out)
 evaluate(d,out)
 print('complete',len(out))

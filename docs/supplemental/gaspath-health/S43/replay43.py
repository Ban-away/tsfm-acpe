"""Fresh forward passes with frozen weights. Match all trial files, and hold the sixth-hour endpoint fixed."""
from hour43 import *
from score42 import watch
def load_weights(model,key):
 model.load_state_dict(torch.load(R/(key+'.pt'),weights_only=True,map_location='cuda'))
 return model.cuda().eval().requires_grad_(False)
def original(net,X):
 return [torch.cat(t) for t in zip(*(run(net,X[j]) for j in np.array_split(np.arange(len(X)),(len(X)+31)//32)))]
def read(net,X,U,s,c,full=False):
 z,loc,scale,v=original(net,X);y=unpack(v)
 q=pooled(z);post=pooled(end42(net,z))
 a=cuda(X[:,-3:].mean(1)[:,None]);d=cuda(np.arcsinh(contrasts(X,U)/c))
 out={'orig':y.cpu().numpy()[None],'recent':a.expand_as(y).cpu().numpy()[None]}
 for seed in SDS:
  b=initial(frozen(seed),z);val=unpack(points(net,end42(net,b),loc,scale))
  out.setdefault('s42',[]).append(val.cpu().numpy())
  for name in (TASK[0]+TASK[1] if full else ['dual']):
   C=load_weights(Contrast(name),f'{name}_{seed}')
   yy=C(net,z,(z if name=='native' else b),loc,scale,d)
   out.setdefault(name,[]).append(yy.cpu().numpy())
  for name in (JOBS[0]+JOBS[1] if full else ['pre','static']):
   H=load_weights(Head(name),f'hour_{name}_{seed}')
   pred=H(post if name=='after' else q,d,y,a,s)
   out.setdefault(name,[]).append(pred.cpu().numpy())
 out={k:np.array(t) for k,t in out.items()}
 beta=pd.read_csv('reports/s42_codex/linear.csv').scale.values.reshape(3,3).T
 out['scale']=out['recent']+beta*(out['orig']-out['recent'])
 A=pd.read_csv('reports/s42_codex/transfer.csv')[['T','N','P']].values.reshape(3,3,3)
 correction=np.einsum('hij,nj->nhi',A-np.eye(3),X[:,-3:].mean(1))
 for name in ['dual','s42','pre','static']:out[name+'_gain']=out[name]+correction
 return out
def saved(name,seed):
 if name in TASK[0]+TASK[1]:return np.load(R/f'{name}_{seed}.npz')['y']
 if name in JOBS[0]+JOBS[1]:return np.load(R/f'hour_{name}_{seed}.npz')['y']
 if name=='recent':return np.load(R/'linear.npz')['recent']
 return np.load(R/'baselines.npz')[name][seed-420]
def verify(d,net,s,c):
 ids=np.concatenate([np.flatnonzero(d['g']==j)[[0,-1]] for j in range(78)])
 a=read(net,d['x'][ids],d['u'][ids],s,c,True)
 rows=[]
 for k,v in a.items():
  if k.endswith('_gain'):continue
  for i,y in enumerate(v):
   err=abs(y-saved(k,i+420)[ids]).max()
   assert err<1.e-4,(k,err)
   rows.append([k,i+420 if len(v)>1 else 0,len(ids),err])
 table('replay_full',rows,'method seed contexts maximum')
 # Apply dual as a true intervention on the last original FFN input, without reconstructing its output by hand.
 ids=ids[::7];X=d['x'][ids];U=d['u'][ids];v=cuda(np.arcsinh(contrasts(X,U)/c))
 k0=cuda(X.transpose(0,2,1).copy()).reshape(-1,48)
 interventions=[]
 for seed in SDS:
  C=load_weights(Contrast('dual'),f'dual_{seed}');a0=frozen(seed)
  def hook(module,inputs):
   H=inputs[0].clone();z=H[:,-3:].reshape(-1,3,3,768)
   delta,rms,_=C.message(z,v);znew=initial(a0,z)+delta*rms
   H[:,-3:]=znew.reshape(-1,3,768)
   return (H,)
  handle=net.encoder.block[-1].layer[2].register_forward_pre_hook(hook)
  try:
   out=net(context=k0,group_ids=torch.arange(len(X),device='cuda').repeat_interleave(3),num_output_patches=3).quantile_preds
   result=unpack(out[:,net.chronos_config.quantiles.index(.5)].reshape(-1,3,48)).cpu().numpy()
  finally:handle.remove()
  diff=np.abs(result-saved('dual',seed)[ids]).max()
  assert diff<1.e-4,diff
  interventions.append([seed,len(ids),diff])
 table('hook',interventions,'seed contexts maximum')
 print('reconstructed',len(rows),'five hook checks')
def sequential(d,net,s,c):
 g=d['g'];p=d['p'];L,f,h,_=watch(d);q=np.flatnonzero(f&(p>=2));truth=h(d['y'])[q,2]
 first=np.r_[True,(np.diff(g)!=0)|~f[:-1]][q]
 obs=np.load(R/'observed.npz')
 xx=np.concatenate([d['x'][q],obs['fx'][q]],axis=1);uu=np.concatenate([d['u'][q],obs['fu'][q]],axis=1)
 r=d['x'][q][:,:,[0,2]]
 prev=r[:,-6:-3].mean(1);now=r[:,-3:].mean(1)
 direction=np.where((prev>L)&(now>L),1,np.where((prev<-L)&(now<-L),-1,0))
 continuous=(np.min(obs['future'][q][:,:,[0,2]]*direction[:,None],axis=1)>L).any(1)
 test=p[q]==2;other=test&~d['case'][q]
 assert len(q)==417 and sum(test&first)==26 and sum(test&first&continuous)==3
 groups=[('all',test),('first',test&first),('other',other),('first_other',other&first),('extra',~test)]
 rows=[];checks=[];directions=[];all_dec={}
 for at,j in [(0,2),(3,1),(5,0)]:
  k=6*at
  X=xx[:,k:k+48];U=uu[:,k:k+48]
  assert k+48<=78 and np.max(abs(xx[:,78:84].mean(1)-d['y'][q,2]))<1e-7
  ix=q+2*at;valid=ix<len(g);valid[valid]=g[ix[valid]]==g[q[valid]]
  assert np.max(abs(X[valid]-d['x'][ix[valid]]))<1e-7 and np.max(abs(U[valid]-d['u'][ix[valid]]))<1e-7
  out=read(net,X,U,s,c)
  for name,b in out.items():
   if not name.endswith('_gain'):
    err=max(abs(z[valid]-saved(name,420+i)[ix[valid]]).max() for i,z in enumerate(b))
    assert err<1.e-4,(at,name,err)
    checks.append([at,name,len(q),sum(valid),err])
   yhat=b[:,:,j];dec=(yhat[:,:,[0,2]]*direction>L).any(2)
   all_dec[at,name]=dec
   for label,M in groups:
    actual=truth[M];yes=dec[:,M];cnt=continuous[M]
    v=abs(yhat[:,M]-d['y'][q[M],-1]).mean(0)
    rows.append([label,at,name,len(yes),sum(M),sum(actual),sum(cnt),(~yes&actual).sum(1).mean(),(yes&~actual).sum(1).mean(),(yes!=actual).mean(),(~yes&cnt).sum(1).mean(),*v.mean(0)])
   if at>0:
    M=test&first
    b0=(all_dec[0,name]!=truth)[:,M];b1=(dec!=truth)[:,M]
    directions.append([at,name,int(M.sum()),(b0&~b1).sum(1).mean(),(~b0&b1).sum(1).mean(),(b0&b1).sum(1).mean()])
 table('update',rows,'subset observed_hours method fits points held continuous missed false_hold wrong missed_continuous T N P')
 table('revisions',directions,'observed_hours method points corrected introduced remaining')
 table('overlap',checks,'observed_hours method positions existing maximum')
 print('fixed decision origin',len(q))
if __name__=='__main__':
 assert torch.cuda.device_count()==1
 card=int(sys.argv[1]);lock=guard(f'replay{card}');d=data();fit=d['p']==0
 s=cuda(np.median(d['x'][fit].std(1),0));c=scales(contrasts(d['x'],d['u']),fit)
 with torch.inference_mode():(verify if card==0 else sequential)(d,net21(0),s,c)

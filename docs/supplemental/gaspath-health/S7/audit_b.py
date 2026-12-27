from common5 import *
R=Path('runs/s7_dsh');D=Path('reports/s7_codex')
sel=np.load(O/'selected.npz')
P=np.load(R/'b_split.npz');V=np.load(R/'b_scores.npz')
idx=np.where(sel['mode']==1)[0];a,r=[sel[k][idx] for k in ('a','r')]
cuts=sel['cuts'];fit=last[a]<cuts[1];cal=(first[a]>=cuts[1])&(last[a]<cuts[2]);test=first[a]>=cuts[2]
assert np.all(fit|cal|test) and last[a[fit]].max()<first[a[cal]].min() and last[a[cal]].max()<first[a[test]].min()
assert np.all(last[r]<first[a]) and np.all(tag[r]==0) and np.all(np.load(O/'match1.npz')['ref'][a,0]==r)
assert (tm[a]-tm[r]>=64).all()
for k,M in [('fit',fit),('cal',cal),('test',test)]:
 assert np.array_equal(P['row_'+k],idx[M]) and np.array_equal(P['a_'+k],a[M]) and np.array_equal(P['r_'+k],r[M])
def short(a,r):
 p=x[q[a]];t=x[q[r]]
 X=[(p[:,1:]-t[:,1:])/[40,.5,.35],(p[:,0]-t[:,0])/40,(p[:,1:]-[3800,28,100])/[1200,12,1],(p[:,0]-p[:,1])/40]
 for K in (1,5):
  def dif(z):
   raw=x[q[z,None]-np.arange(1,K+1)]-x[q[z],None]
   return np.clip(raw/[100,100,1,.15],-10,10).mean(1)
  g,h=dif(a),dif(r)
  X.extend([g-h,abs(g)-abs(h)])
 return np.column_stack(X)
X=short(a,r);Y=y[q[a],0]-y[q[r],0]
def predict(train,m):
 sd=X[train].std(0);sd[sd<1e-9]=1.
 z=(X-X[train].mean(0))/sd
 u=z[train];v=Y[train]
 w=np.linalg.solve(u.T@u+.01*np.eye(u.shape[1]),u.T@(v-v.mean()))
 return v.mean()+z[m]@w
assert np.allclose(predict(fit,I[:len(a)]),V['pred_full'],atol=2e-6)
err=np.full(len(a),np.nan)
for g in np.unique(s[a[fit]])[10:]:
 t=s[a]==g; h=last[a]<first[a[t]].min()
 assert fit[h].all()
 err[t]=abs(Y[t]-predict(h,t))
err[~fit]=abs(Y[~fit]-predict(fit,~fit))
assert np.allclose(err,V['absresid'],equal_nan=True,atol=2e-6)
print("OOS verified",np.isfinite(err[fit]).sum())
br=pd.read_csv("reports/s7_dsh/B_results.csv")
stat=[]
def mean(w,g):return by(w,g).mean()
def audit(k,z,phase,pred,stats):
 m=cal if phase=='calibration' else test
 g=s[a[m]];t=err[m];move=abs(tag[a[m]])==1
 v=stats.query("model==@k and seed==@z and fold==@phase").iloc[0]
 loss=np.maximum(.9*(t-pred),.1*(pred-t))
 keep=np.zeros(len(t),bool)
 for l in np.unique(g):
  w=np.where(g==l)[0];keep[w[np.argsort(pred[w],kind='stable')[:int(np.ceil(len(w)*.8))]]]=True
 score=[mean(loss,g),mean(t<=pred,g),mean(t,g),mean(t[keep],g[keep]),keep[move].mean()]
 assert np.allclose(score,[v.pinball_q90,v.coverage,v.mae_full,v.offline80_mae,v.offline80_moving_retention],atol=2e-6),(score,v)
 keep=pred<=v.fixed80_threshold
 stat.append([k,phase,z,*score,mean(keep,g),keep.mean(),keep[move].mean(),len(set(g[keep])),(pred<0).mean()])
for k in ('dist_only','age_short','pre','rand'):
 for z in [42,123,789]:
  for phase in ('calibration','terminal'):
   audit(k,z,phase,V[f'{k}_{z}_{phase}'],br)
cols='model phase seed loss coverage full_mae rank_mae rank_moving fixed_run_cov fixed_point_cov fixed_move_cov supported_runs negative'.split()
t=pd.DataFrame(stat,columns=cols).groupby(['model','phase']).mean().drop(columns='seed')
print(t.round(3).to_string())
t.to_csv(D/'review_B.csv',float_format='%.8f')
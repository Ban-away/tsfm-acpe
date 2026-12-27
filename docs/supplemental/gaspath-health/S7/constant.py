from common5 import *
D=Path('reports/s7_codex'); R=Path('runs/s7_dsh')
M=np.load(O/'selected.npz');a=M['a'][M['mode']==1];cuts=M['cuts']
V=np.load(R/'b_scores.npz')
err=V['absresid'].astype(float)
fit=(last[a]<cuts[1])&np.isfinite(err)
cal=(first[a]>=cuts[1])&(last[a]<cuts[2]);te=first[a]>=cuts[2]
g=s[a]
# A constant empirical training quantile with equal weight per complete training segment.
def quant(z,k):
 _,ix,cnt=np.unique(g[k],return_inverse=True,return_counts=True)
 p=np.argsort(z);w=1./cnt[ix[p]]
 return z[p[np.searchsorted(w.cumsum(),.9*w.sum())]]
u=quant(err[fit],fit)
print('train constant',u)
def loss(v,b):
 d=err[b]-v
 return by(np.maximum(.9*d,-.1*d),g[b])
results=[]
def report(key,phase,b,p):
 L0=loss(u,b)
 # Compare raw forecasts and additive calibration shift estimated ONLY on calibration.
 for label in ('raw','shift'):
  ds=[]
  for pred,val in p:
   yhat=pred if label=='raw' else np.maximum(0,pred+quant(err[cal]-val,cal))
   const=u if label=='raw' else quant(err[cal],cal)
   ds.append([loss(yhat,b),by((err[b]<=yhat).astype(float),g[b]),loss(yhat,b)-loss(const,b)])
  l,c,d=np.mean(ds,axis=0)
  results.append([key,phase,label,l.mean(),c.mean(),d.mean(),*ci(d)])
for phase,b in [('terminal',te)]:
 report('constant',phase,b,[(u,u)])
 for k in ('dist_only','age_short','pre','rand'):
  report(k,phase,b,[(V[f'{k}_{z}_{phase}'],V[f'{k}_{z}_calibration']) for z in [42,123,789]])
# extra
df=pd.DataFrame(results,columns='model fold post loss coverage vs_constant lo hi'.split())
df.to_csv(D/'constant.csv',index=False,float_format='%.8f')
print(df.round(4).to_string(index=False))

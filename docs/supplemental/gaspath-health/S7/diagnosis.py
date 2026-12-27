from common5 import *
D=Path('reports/s7_codex'); R=Path('runs/s7_dsh')
M=np.load(O/'selected.npz');a=M['a'][M['mode']==1];cuts=M['cuts']
V=np.load(R/'b_scores.npz');C=np.load(R/'c_scores_pre.npz');K=np.load(R/'c_control_scores.npz')
err=V['absresid'].astype(float);g=s[a]
cal=(first[a]>=cuts[1])&(last[a]<cuts[2]);te=first[a]>=cuts[2]
rows=[]
for phase,m in [('calibration',cal),('terminal',te)]:
 t=err[m];h=g[m]
 def score(p):
  pred=np.maximum(p.astype(float),0)
  d=t-pred
  low=by(.9*np.maximum(0,d),h)
  high=by(.1*np.maximum(0,-d),h)
  keep=np.zeros(len(t),bool)
  for G in np.unique(h):
   ix=np.where(h==G)[0]
   keep[ix[np.argsort(p[ix],kind='stable')[:int(np.ceil(len(ix)*.8))]]]=True
  return np.stack((low,high,by(pred,h),by(t[keep],h[keep])))
 for k in ['age_short','pre','external','internal']:
  def get(z):
   if k=='internal':return C[f'{phase}_{z}']
   if k=='external':return K[f'external_phi_cache_pre_{phase}_{z}']
   return V[f'{k}_{z}_{phase}']
  stat=np.mean([score(get(z)) for z in [42,123,789]],axis=0)
  if k=='age_short':base=stat
  delta=stat[3]-base[3]
  rows.append([phase,k,len(delta),*stat.mean(1),delta.mean(),*ci(delta),int((delta<0).sum())])
df=pd.DataFrame(rows,columns='period model runs under_loss over_loss mean_q90 mae80 vs_short lo hi wins'.split())
df.to_csv(D/'diagnosis.csv',index=False,float_format='%.8f')
print(df.round(4).to_string(index=False))
import torch
for kind in ['pre','rand']:
 for seed in [42,123,789]:
  ck=torch.load(R/f'c_head_{kind}_{seed}.pt',map_location='cpu',weights_only=True)
  assert (ck['branch'],ck['seed'],ck['steps'],ck['mid'])==(kind,seed,1200,6)
  assert all(torch.isfinite(v).all() for p in ['qnet','adapter'] for v in ck[p].values())
print('6 finite checkpoints')

from common5 import *
D=Path('reports/s7_codex'); R=Path('runs/s7_dsh');E=Path('reports/s7_dsh')
M=np.load(O/'selected.npz');a=M['a'][M['mode']==1];cuts=M['cuts']
V=np.load(R/'b_scores.npz')
err=V['absresid'].astype(float);g=s[a]
cal=(first[a]>=cuts[1])&(last[a]<cuts[2]);te=first[a]>=cuts[2]
T=np.load(R/'c_control_scores.npz')
control=pd.read_csv(E/'C_control_results.csv')
rows=[];losses={};risks={}
for br in ['pre','rand']:
 import json
 assert json.loads((E/f'C_zero_check_{br}.json').read_text())['max_abs']<1e-5
 t=np.load(R/f'c_scores_{br}.npz')
 stats=pd.read_csv(E/f'C_results_{br}.csv')
 for how in ['physics_internal','external_phi_cache','same_scale_cache_readout']:
  for seed in [42,123,789]:
   name=f'{br}_{how}'
   def score(f):return (t[f'{f}_{seed}'] if how=='physics_internal' else T[f'{how}_{br}_{f}_{seed}']).astype(float)
   xcal=score('calibration')
   _,ix,cnt=np.unique(g[cal],return_inverse=True,return_counts=True)
   order=np.argsort(xcal)
   cum=np.cumsum(1/cnt[ix[order]])
   thr=np.interp(.8,cum/cum[-1],xcal[order])
   for fold,mask in [('calibration',cal),('terminal',te)]:
    z=score(fold);e=err[mask];h=g[mask];d=e-z;mov=abs(tag[a[mask]])==1
    assert np.isfinite(z).all()
    loss=by(np.maximum(.9*d,-.1*d),h)
    keep=np.zeros(len(z),bool)
    for k in np.unique(h):
     j=np.where(h==k)[0];keep[j[np.argsort(z[j],kind='stable')[:int(np.ceil(len(j)*.8))]]]=True
    risk=by(e[keep],h[keep]);fix=z<=thr
    t0=stats if how=='physics_internal' else control
    row=t0[(t0.branch==br)&(t0.seed==seed)&(t0.model==how)&(t0.fold==fold)]
    assert len(row)==1
    ref=row[['pinball_q90','coverage','offline80_mae','offline80_moving_retention','fixed80_threshold','fixed80_coverage','fixed80_moving_retention']].values[0]
    vv=[loss.mean(),by(e<=z,h).mean(),risk.mean(),keep[mov].mean(),thr,fix.mean(),fix[mov].mean()]
    assert np.allclose(vv,ref,atol=2e-6),(vv,ref)
    rows.append([name,fold,seed,*vv,by(fix,h).mean(),(z<0).mean()])
    losses.setdefault((name,fold),[]).append(loss)
    risks.setdefault((name,fold),[]).append(risk)
df=pd.DataFrame(rows,columns='model fold seed loss coverage offline_mae offline_moving cutoff fixed_cov fixed_moving run_cov negative'.split())
df.to_csv(D/'review_C.csv',index=False,float_format='%.8f')
print(df.query('fold=="terminal"').groupby('model').mean(numeric_only=True).drop(columns=['seed']).round(4).to_string())
contr=[]
for v,label in [(losses,'q90_loss'),(risks,'rank_mae')]:
 for (key,f),l in v.items():
  if key!='pre_physics_internal':continue
  for (baseline,period),b in v.items():
   if period!=f or key==baseline:continue
   dif=np.array(l)-np.array(b)
   d=dif.mean(0)
   contr.append([label,period,baseline,d.mean(),*ci(d),*(dif.mean(1))])
out=pd.DataFrame(contr,columns='metric period baseline mean_diff lo hi seed42 seed123 seed789'.split())
out.to_csv(D/'review_C_paired.csv',index=False,float_format='%.8f')
print(out.query('period=="terminal"').round(4).to_string(index=False))

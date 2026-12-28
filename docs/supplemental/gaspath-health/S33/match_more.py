"""Additional within-run restrictions. Input definitions inherited from match33."""
from match33 import D,write,match,g,p,sel,t,S,score,pred,delta,raw,cross,lag,labels,summarize,amp,dp,np
U,V=match(2,6,1)
core=np.unique(g[U])
base=(p[sel]==2)&np.isin(g[sel],core)
ids=np.isin(sel,np.r_[U,V])
rows=[];binned=[];timing=[]
for label,hours in [('all',1.e6),('h96',96),('h48',48),('h24',24),('h12',12)]:
 P,Q=match(2,6,1,hours)
 assert np.all(abs(t[P]-t[Q])<=3600*hours)
 i=np.searchsorted(sel,P);j=np.searchsorted(sel,Q);gp=g[P]
 assert np.all(gp==g[Q]) and np.all(S[P]>0) and np.all(S[Q]<0)
 for what,v in [('temperature',score[:,5]),('speed',score[:,1]),('pressure',score[:,2]),('supply',score[:,3]),('vane',score[:,4]),('extra',pred['extra'])]:
  if len(gp):rows.append([label,what,*summarize(v[i],v[j],gp)])
 for mult in [1,2,3]:
  ok=(abs(delta)>=mult*raw[:,:64].std(1))&(abs(delta)>1e-8)&cross.any(1)
  for n in [1,2,3,4,5]:
   l=ok[:,n]&ok[:,0];ix=l[i]&l[j]
   if ix.any():timing.append([label,mult,labels[n],*summarize(lag[i,n][ix],lag[j,n][ix],gp[ix])])
for sign in [-1,1]:
 a0=base&(dp[sel]*sign>0)
 for name,q0 in [('all',a0),('matched',a0&ids),('others',a0&~ids)]:
  gp=g[sel[q0]];gs=np.unique(gp)
  mat=np.column_stack([pred['extra'][q0],abs(pred['prior'][q0]),abs(pred['filter'][q0]),amp[sel[q0]],score[q0,5]])
  val=np.stack([mat[gp==e].mean(0) for e in gs])
  binned.append([sign,name,len(gp),len(gs),*val.mean(0)])
cols='pairs runs up down delta low high positive_runs omit_low omit_high'
write('match_time',rows,'window quantity '+cols)
write('match_lag',timing,'window factor quantity '+cols)
write('match_selection',binned,'direction scope windows groups extra prior filter power_amp temp_per100')
print('COMPLETE')

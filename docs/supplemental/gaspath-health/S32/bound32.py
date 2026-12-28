from reference32 import *
def main():
 h=lock('bound');folder=Path('runs/s31_codex')
 x=dict(np.load(folder/'extend.npz'));s=np.load(folder/'short.npz')
 d=np.load('runs/s21_codex/base.npz');v=np.load(folder/'estimates.npz')
 G=np.flatnonzero(s['long']);g=x['g'];step=x['step'];q=x['q']
 t0=np.flatnonzero(step==0)[G]
 sel=np.flatnonzero(np.isin(g,G)&(step*65-65>=1499))
 group=np.searchsorted(G,g[sel]);p=x['period'][sel];test=p==2;cal=p==1
 event=g[np.searchsorted(q,x['t'])];other=test&(g[sel]!=event)
 assert test.sum()==7615 and len(set(group[test]))==30
 weights=pd.read_csv(D/'anchor_weights.csv');pair=np.column_stack([sel-1,sel])
 ix=t0[:,None]+np.arange(20);first=np.flatnonzero(d['step']==0)[:,None]+np.arange(48)
 old=x['y'][pair]-d['r'][first].mean(1)[group,None]
 _,inv,n=np.unique(group[cal],return_inverse=True,return_counts=True)
 wt=1/n[inv]/len(n)
 rows=[];delta={};diff=[];counts=[]
 for name in ['day','raw','constant','plain','tangent','random']:
  if name!='day':
   a=weights.query("method==@name+'_20_fit'").weight.to_numpy()
   a=a/a.sum();assert len(a)==20 and min(a)>=0
   z=x['y']-v[name];F=z[ix];E=F[:,:10].mean(1);L=F@a
  for policy in (['day'] if name=='day' else ['c10','c20','c25','c40','c60','c80','b125','b250','b500','b750']):
   tag=name if name=='day' else name+'_'+policy
   def update(u):
    if policy[0]=='c':return u.clip(-int(policy[1:])/100,int(policy[1:])/100)
    return u*int(policy[1:])/1000
   if name=='day':y=old
   else:y=z[pair]-(E+update(L-E))[group,None]
   pre=signed(y);q0=abs(pre[cal]);order=np.argsort(q0)
   own=np.quantile(q0,.99,method='higher');eq=q0[order[np.searchsorted(wt[order].cumsum(),.99)]]
   if name=='day':cut=own
   for onset,ramp in [(0,0),(6,0),(12,0),(18,0),(0,12),(6,12),(12,12)]:
    def profile(s):return np.clip((s-60*onset+.5)/(60*ramp),0,1) if ramp else 1.*(s>=60*onset)
    gains=[]
    for amp in [-2.,2.]:
     if name=='day':
      gain=np.full(len(y),1-profile(59+np.arange(1440)).mean())
     else:
      u=amp*profile(np.arange(20)[:,None]*65+np.arange(64)).mean(1)
      m=u[:10].mean();l=a@u
      gain=1-(m+update(L-E+l-m)-update(L-E))[group]/amp
     assert min(gain)>-1e-6 and max(gain)<1.000001
     if policy in ('c25','b250') and onset>=12:assert min(gain)>.749999
     gains.append(gain)
    neg,pos=gains
    for rule,b in [('own',own),('shared',cut),('equal',eq)]:
     bg=abs(pre)>b
     lo=(~bg)&(signed(y-2*neg[:,None])<-b);hi=(~bg)&(signed(y+2*pos[:,None])>b)
     vals=np.stack([abs(y[:,1]),bg,.5*lo+.5*hi,lo&hi,.5*(neg+pos)],1)
     out=by(vals[test],group[test])
     rows.append([tag,onset,ramp,rule,b,min(min(neg[test]),min(pos[test])),*out.mean(0),*by(vals[other],group[other]).mean(0)])
     if onset==12 and not ramp:delta[tag,rule]=out
 for (key,rule),out in delta.items():
  for ctrl in ['day','raw_c25','constant_c25','random_c25','plain_c25']:
   for j,metric in enumerate(['mae','background','added','both','retention']):
    v0=out[:,j]-delta[ctrl,rule][:,j]
    diff.append([key,ctrl,rule,metric,sum(v0>1e-6),v0.mean(),*ci(v0)])
 write('bound',rows,'method onset ramp rule cut minimum mae background added both retention rest_mae rest_background rest_added rest_both rest_retention')
 write('bound_diff',diff,'method control rule metric higher delta low high')
 print('complete')
if __name__=='__main__':main()

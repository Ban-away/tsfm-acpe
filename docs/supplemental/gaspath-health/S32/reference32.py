from base32 import *
from scipy.optimize import minimize
def signed(v):
 return np.where(v[:,0]*v[:,1]>0,np.sign(v[:,1])*np.min(abs(v),1),0)
def main():
 h=lock('reference');folder=Path('runs/s31_codex')
 x=np.load(folder/'extend.npz');s=np.load(folder/'short.npz')
 d=np.load('runs/s21_codex/base.npz');v=np.load(folder/'estimates.npz')
 G=np.flatnonzero(s['long']);g=x['g'];step=x['step'];q=x['q']
 t0=np.flatnonzero(step==0)[G]
 sel=np.flatnonzero(np.isin(g,G)&(step*65-65>=1499))
 group=np.searchsorted(G,g[sel]);p=x['period'][sel];test=p==2;cal=p==1
 event=g[np.searchsorted(q,x['t'])];other=test&(g[sel]!=event)
 assert test.sum()==7615 and len(set(group[test]))==30
 assert (g[sel-1]==g[sel]).all() and (q[sel]-q[sel-1]==65).all()
 tr=(p==0)&(step[sel]*65+64<=72*60)
 _,iv,ct=np.unique(group[tr],return_inverse=True,return_counts=True)
 wt=1/ct[iv]/len(ct)
 models={};refs={};coefs=[]
 pair=np.column_stack([sel-1,sel])
 origin=x['y']
 first=np.flatnonzero(d['step']==0)[:,None]+np.arange(48)
 models['day']=origin[pair]-d['r'][first].mean(1)[group,None]
 refs['day']=(59+np.arange(1440),np.ones(1440)/1440)
 for n in (5,10,20):
  ix=t0[:,None]+np.arange(n)
  assert (g[ix]==G[:,None]).all()
  for name in ['raw','constant','plain','tangent','random']:
   z=origin-v[name];B=z[ix]
   r=z[sel[tr],None]-B[group[tr]]
   def obj(a):return wt@np.sqrt((r@a)**2+.01)+.01*sum((a-1/n)**2)
   opt=minimize(obj,np.ones(n)/n,bounds=[(0,1)]*n,constraints={'type':'eq','fun':lambda w:w.sum()-1},method='SLSQP',options={'ftol':1e-10,'maxiter':500})
   assert opt.success and min(opt.x)>=0 and abs(opt.x.sum()-1)<1e-7
   for mode,a in [('mean',np.ones(n)/n),('later',np.r_[0,0,np.ones(n-2)/(n-2)]),('fit',opt.x)]:
    tag=f'{name}_{n}_{mode}';models[tag]=z[pair]-(B@a)[group,None]
    refs[tag]=((65*np.arange(n)[:,None]+np.arange(64)).ravel(),np.repeat(a/64,64))
    if mode=='fit':coefs.extend([[tag,len(ct),j+1,num] for j,num in enumerate(a)])
 rows=[];delta={};diff=[]
 for key,y in models.items():
  z=signed(y);t=np.quantile(abs(z[cal]),.99,method='higher')
  if key=='day':cut=t;assert abs(t-1.4325860283)<1e-6
  times,w=refs[key]
  for onset,ramp in [(0,0),(6,0),(12,0),(18,0),(0,12),(6,12),(12,12)]:
   def profile(s):return np.clip((s-60*onset+.5)/(60*ramp),0,1) if ramp else 1.*(s>=60*onset)
   gain=1-w@profile(times)
   assert -1e-6<=gain<=1.000001
   assert np.min((step[sel]-1)*65)>=(onset+ramp)*60
   for rule,b in [('own',t),('shared',cut)]:
    bg=abs(z)>b
    lo=(~bg)&(signed(y-2*gain)<-b);hi=(~bg)&(signed(y+2*gain)>b)
    vals=np.stack([abs(y[:,1]),bg,.5*lo+.5*hi,lo&hi],1)
    out=by(vals[test],group[test])
    rows.append([key,onset,ramp,rule,b,gain,len(out),*out.mean(0),*by(vals[other],group[other]).mean(0)])
    if rule=='own' and onset==12 and not ramp:delta[key]=out
 for key in ['plain_10_mean','tangent_10_mean','plain_10_fit','plain_5_mean','plain_20_mean']:
  for ctrl in ['day','raw_10_mean','constant_10_mean','random_10_mean','plain_10_mean']:
   for j,metric in enumerate(['mae','background','added','both']):
    z=delta[key][:,j]-delta[ctrl][:,j]
    diff.append([key,ctrl,metric,z.mean(),*ci(z)])
 write('anchor',rows,'method onset ramp rule cut retention groups mae background added both rest_mae rest_background rest_added rest_both')
 write('anchor_diff',diff,'method control metric delta low high')
 write('anchor_weights',coefs,'method fit_groups position weight')
 print('validated',len(ct),len(rows))
if __name__=='__main__':main()

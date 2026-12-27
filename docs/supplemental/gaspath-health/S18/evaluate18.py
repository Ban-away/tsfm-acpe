from fit18 import *
def predictor(k,m):
 if m=='base':return lambda x:np.zeros(x.shape[:-1])
 nets=[]
 for sd in seeds:
  name=f'{k}_{m}_{sd}'
  state=torch.load(R/(name+'.pt'),weights_only=True,map_location='cpu')
  assert state['name']==name
  net=Link(m);net.load_state_dict(state['net']);net.eval()
  nets.append(net)
 @torch.no_grad()
 def pred(X):
  v=torch.from_numpy(((X.reshape(-1,X.shape[-1])-state['mid'])/state['scale']).clip(-12,12).astype('f'))
  return np.mean([net(v).numpy().astype(float)*state['sy'] for net in nets],0).reshape(X.shape[:-1])
 return pred
def allpairs(k):
 j=I[(cal|te)&(age>=299)]
 X,e,t=pairs(k,288,j)
 out=np.zeros((n,12));out[j]=X
 v=np.zeros(n);v[j]=e
 return out,v
def assess():
 lock=guard('evaluate')
 score=[];simulation=[];diag=[];stats=[];qc=[];comparisons=[]
 raw=component(change('pre','robust'))[:,0]
 original=calibration(raw[:,None],.005,1.5)[2]
 masks={'early10':parts['early'][original[parts['early']]&(abs(raw[parts['early']])>10)],'short_confirmed':parts['short'][original[parts['short']]],'long_confirmed':jt[original[jt]]}
 assert list(map(len,masks.values()))==[146,181,679]
 inc=inject('new',24);fraction=inc[:,-1]-inc[:,0]
 signed=np.array([-1.,1.])
 table={}
 for k in ['pre','shortOnly','rand1','rand2','rand3']:
  X,e=allpairs(k)
  if k=='pre':assert np.max(abs(e[parts['all']]-raw[parts['all']]))<1e-8
  for m in ['base']+(list(cols) if k=='pre' else ['mech']):
   fun=predictor(k,m);adjust=fun(X);d=e-adjust
   assert np.isfinite(d).all()
   flipped=X[ix].copy();flipped[:,:,3:]*=-1
   reciprocity=abs(fun(flipped)+adjust[ix]).max()
   if m!='free':assert reciprocity<1.e-5
   mu,w,alarm=calibration(d[:,None],.005,1.5)
   assert alarm[jc].mean()<=.005 and eventrate(alarm,jc)<=1.5
   qc.append([k,m,mu.item(),w.item(),alarm[jc].mean(),eventrate(alarm,jc),reciprocity])
   for part,j in parts.items():
    u=by(abs(d[j]),s[j]);table[k,m,part]=u
    score.append([k,m,part,len(set(s[j])),len(j)/12,u.mean(),np.mean(abs(d[j])),np.quantile(abs(d[j]),.95),alarm[j].mean(),eventrate(alarm,j),np.sum(alarm[j]&original[j]),np.sum(alarm[j]&~original[j])])
   for part,j in masks.items():
    diag.append([k,m,part,len(j),np.median(e[j]),np.median(adjust[j]),np.median(d[j]),np.median(abs(d[j])),alarm[j].mean()])
   for amp in [2,4]:
    for label,mult in [('temp',0),('same',1),('opposite',-1)]:
     offset=fraction[None,:,None]*signed[None,None,:]*amp
     v=np.broadcast_to(X[ix][:,:,None,:],(len(ids),3,2,12)).copy()
     for col,c in [(6,3),(7,1.5),(10,3),(11,1.5)]:v[:,:,:,col]+=offset*mult*c
     injected=e[ix][:,:,None]+offset-fun(v)
     good=((injected-mu)*signed>w).all(1)&~alarm[ids,None]
     rr=clean_group(good)
     table[k,m,label,amp]=rr
     shift=(injected[:,-1]-d[ids,None])*signed
     simulation.append([k,m,amp,label,rr.mean(),np.median(rr),np.median(shift),np.mean(shift<=0),alarm[ids].sum(),np.mean(good)])
   if k=='pre' and m in ['base','mech','combined','raw','free','linear']:
    for label,p in [('lower',abs(X[jt,3])<=100),('higher',abs(X[jt,3])>100)]:
     j=jt[p]
     stats.append([m,label,len(j),len(set(s[j])),by(abs(d[j]),s[j]).mean(),abs(d[j]).mean(),alarm[j].mean()])
  print('evaluated',k)
 for k,m in [('pre',m) for m in ['base','speed','pressure','combined','linear','free','raw','boundary']]+[(u,'mech') for u in ['shortOnly','rand1','rand2','rand3']]:
  for key in [('all',),('long',)]+[(t,a) for t in ['temp','same','opposite'] for a in [2,4]]:
   delta=table[('pre','mech')+key]-table[(k,m)+key]
   comparisons.append([k,m,'_'.join(map(str,key)),delta.mean(),*ci(delta),np.sum(delta>1e-9),np.sum(delta< -1e-9)])
 save('scores',score,'encoder method part runs hours run_mae point_mae p95 occupancy per100 kept new')
 save('injected',simulation,'encoder method amplitude path detected median_run median_signed_shift reversed background pooled')
 save('episodes',diag,'encoder method group points median_original median_correction median_remaining median_abs_remaining retained')
 save('checks',qc,'encoder method center threshold calibration_occ cal_per100 reversal_error')
 save('strata',stats,'method group points runs run_mae point_mae occupancy')
 save('paired',comparisons,'encoder method target diff lo hi positive negative')
 print('COMPLETE')
if __name__=='__main__':assess()

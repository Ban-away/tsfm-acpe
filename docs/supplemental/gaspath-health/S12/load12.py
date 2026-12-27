from monitor12 import *
# Condition residual scale on measured mechanical activity, without using monitored temperatures.
pred=np.load(R/'strong.npz')
mechanical=inputs(w)[:,:,:3]
feat=np.stack([np.ptp(mechanical[:,96:128+16*k],axis=1) for k in range(1,9)],1)
z=np.log1p(feat)
z=np.clip((z-z[tr].mean((0,1)))/z[tr].std((0,1)).clip(.001),-3,3)
z=np.concatenate([np.ones_like(z[:,:,:1]),z],2)
x=z[tr].reshape(-1,4);b=x.T*np.repeat(weights(g[tr])/8,8)
def adjustment(u):
 m=np.stack([np.log1p(abs(u[:,:,0])),np.log1p(np.median(abs(u[:,:,1:]),2))],2)
 coef=np.linalg.solve(b@x+.01*np.eye(4),b@m[tr].reshape(-1,2))
 l=z@coef
 return np.exp((l-l[tr].mean(0)).clip(-2,2))[:,:,[0]+[1]*8]
rows=[];bias=[]
quiet=np.ptp(w[:,:,0],1)<=1
for key in ['mean128','0_raw','0_full','0_isolated','0_uni','pooled','conditional_0_isolated','conditional_mean128']:
 r=y-pred[key];loc,scale,base,cut=reference(r,'median')
 d=adjustment((decompose(r,'median')-loc)/scale)
 for model,div in [('original',np.ones_like(d)),('conditioned',d)]:
  def statistic(res):return confirm((decompose(res,'median')-loc)/(scale*div))
  p=abs(statistic(r)).max((1,2));cut=threshold(p[ca],g[ca])
  alert=p>cut
  for tag,flag in [('all',te),('no_command_step',te&quiet)]:
   bias.append([key,model,tag,flag.sum(),len(set(g[flag])),alert[flag].sum(),len(set(g[flag&alert])),avg(alert[flag].astype(float),g[flag])])
  for kind,amp,delta,truth in perturb():
   score1=confirm((decompose(r[None,te]+delta[:,None],'median')-loc)/(scale*div[te]))
   ok,al=score(score1,truth,cut,~alert[te])
   v=by(ok.mean(0),g[te]);bg=by(alert[te].astype(float),g[te])
   loo=(v.sum()-v)/(len(v)-1)
   rows.append([key,model,kind,amp,avg(alert[ca].astype(float),g[ca]),bg.mean(),v.mean(),loo.min(),loo.max()])
   if model=='original' and amp==1:
    a=pd.read_csv(D/'terminal.csv')
    check=a.query("method==@key and kind==@kind and shape=='linear' and amp==1 and rule=='confirmed'").exact_new.item()
    assert abs(check-v.mean())<1e-7
p=pd.DataFrame(rows,columns='method scale kind amplitude calibration background exact_new loo_min loo_max'.split())
p.to_csv(D/'conditioned.csv',index=False,float_format='%.8f')
print(p.query("amplitude==1").pivot(index=['method','scale','background'],columns='kind',values='exact_new').round(4).to_string())
pd.DataFrame(bias,columns='method scale subset windows runs alerts runs_affected background'.split()).to_csv(D/'background.csv',index=False,float_format='%.8f')

from local13 import *
def modelset():
 p=baseline()
 c=split(p['history'])[0]
 for key in ['isolated','full','dynamic','live']:
  z=np.load(R/f'cov_{key}.npz')['out'].astype(float)
  p['cov_'+key]=z
  p['contrast_'+key]=c+split(z)[1]
  p['joint_'+key]=regress(np.concatenate([X,split(z)[0]],2),split(Y)[0])+split(p['history'])[1]
 return p
def calibrate(r,mult):
 loc,sd,_=reference(r[:len(y)])
 den=sd*mult
 bg=abs(confirm((decomp(r)-loc)/den)).max((1,2))
 th=levels(bg[:len(y)],ca)['phase95']
 return loc,den,bg,th
def evalset(p,tag):
 records=[];detail=[];errors=[];delta={};cirows=[];cases=[]
 ramp=np.arange(1,129).reshape(8,16).mean(1)/128
 mult=np.maximum(1,exposure(V)/60)
 for key,pred in p.items():
  r=Y-pred
  loc,den,bg,th=calibrate(r,mult)
  clean=bg<=th[S]
  for k in [1,2,3]:
   ix=F==k
   for j,label in enumerate(['low','recent','active','all']):
    m=ix&(S==j) if j<3 else ix
    error=by(np.stack([abs(e[m]).mean((1,2)) for e in [r,*split(r)]],1),G[m])
    errors.append([key,k,label,m.sum(),len(error),*error.mean(0),avg((~clean[m]).astype(float),G[m])])
    if j==3:
     for count,met in enumerate(['probe','common','local']):delta[key,k,met]=error[:,count]
     delta[key,k,'background']=by((~clean[m]).astype(float),G[m])
  if key.startswith('open_'):continue
  for kind,dims,truth in attacks():
   for amp in ([.5,1.,2.] if key in ['history','power8','pressure8','contrast_live','joint_live','cov_live','contrast_full'] else [1.]):
    for k in [2,3]:
     m=F==k;ss=S[m];gg=G[m]
     for shape in (['ramp','late','jump'] if amp==1 and kind=='one' and key in ['history','power8','pressure8','contrast_live','joint_live','cov_live','contrast_full'] else ['ramp']):
      a1=np.arange(1,129)
      factor=ramp if shape=='ramp' else ((np.clip((a1-64)/64,0,1) if shape=='late' else (a1>64)).reshape(8,16).mean(1))
      change=amp*dims[:,None,:]*factor[None,:,None]
      u=confirm((decomp(r[None,m]+change[:,None])-loc)/den[m])
      ok,al=score(u,truth,th[ss],clean[m])
      rate=by(ok.mean(0),gg)
      v=[avg(ok.mean(0)[ss==j],gg[ss==j]) for j in range(3)]
      records.append([key,k,kind,amp,shape,avg((~clean[m]).astype(float),gg),avg(al.mean(0),gg),rate.mean(),*v])
      if amp==1 and shape=='ramp':
       delta[key,k,kind]=rate
       if kind=='one':
        for i in range(8):cases.append([key,k,i+1,avg(ok[[i,i+8]].mean(0),gg)])
 for (key,k,met),v in delta.items():
  for ref in ['history','power8','cov_full']:
   d=v-delta[ref,k,met]
   cirows.append([key,k,met,ref,len(d),sum(d>0),d.mean(),*np.quantile(np.random.default_rng(42).choice(d,(5000,len(d))).mean(1),[.025,.975])])
 for nm,rec,cols in [('results',records,'method period kind amp shape background any_new exact_new low recent active'),('errors',errors,'method period phase windows runs probe common local background'),('comparisons',cirows,'method period metric ref runs higher delta low high'),('channel',cases,'method period probe exact_new')]:
  a=pd.DataFrame(rec,columns=cols.split())
  a.to_csv(D/(tag+'_'+nm+'.csv'),index=False,float_format='%.8f')
  if nm=='results':print(a.query("amp==1 and shape=='ramp' and period==3").pivot(index=['method','background'],columns='kind',values='exact_new').round(4).to_string())
 print('COMPLETE')
if __name__=='__main__':
 p=modelset();atomic(R/'compare.npz',**p)
 evalset(p,'online')

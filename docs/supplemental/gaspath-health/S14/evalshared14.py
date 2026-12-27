from joint13 import union,exposure,confirm,attacks,score,threshold,cond,regress
from data14 import *
def main():
 v,y,c,l,f,phase0,b=union()
 raw=np.vstack([np.load('runs/s13_codex/'+k+'_full.npz')['out'] for k in ['cov','bridge']]).astype(float)
 pool={'frozen':raw}
 jobs=[]
 for typ in ['sgru','stcn']:
  vals=[]
  for seed in [42,123,789]:
   name=typ+str(seed);a=np.load(R/(name+'.npz'))
   jobs.append([name,a['npar'].item(),a['epoch'].item(),a['curve'].min()])
   pool[name]=a['out'].astype(float);vals.append(pool[name])
  pool[typ]=np.mean(vals,0)
 pd.DataFrame(jobs,columns='model parameters epoch validation'.split()).to_csv(D/'shared_training.csv',index=False)
 log=[];errs={}
 z=cond(v)
 for key,p in pool.items():
  mc,lc=split(p)
  c[key]=regress(np.concatenate([z,mc],2),split(y)[0])
  l[key]=lc
  for mode,pred in [('direct',p),('hybrid',c[key]+lc)]:
   r=pred-y
   for i in [1,2,3,4]:
    flag=f==i
    e=by(np.stack([abs(u[flag]).mean((1,2)) for u in [r,*split(r)]],1),b[flag])
    errs[key,mode,i]=e
    log.append([key,mode,i,*e.mean(0)])
 out=pd.DataFrame(log,columns='method mode period probe common local'.split());out.to_csv(D/'shared_errors.csv',index=False,float_format='%.8f')
 print(out.query("method in ['frozen','sgru','stcn'] and period!=1").round(5).to_string(index=False))
 contrast=[]
 for (key,mode,i),e in errs.items():
  if key not in ['frozen','sgru','stcn']:continue
  for ref in ['frozen','sgru','stcn']:
   d=e-errs[ref,mode,i]
   contrast.append([key,mode,i,ref,len(e),sum(d[:,0]<0),d[:,0].mean(),*np.quantile(np.random.default_rng(42).choice(d[:,0],(5000,len(d))).mean(1),[.025,.975])])
 pd.DataFrame(contrast,columns='method mode period ref runs better delta low high'.split()).to_csv(D/'shared_error_pairs.csv',index=False,float_format='%.8f')
 div=np.maximum(1,exposure(v)/60)
 ramp=np.arange(1,129).reshape(8,16).mean(1)/128
 rows=[];st=[];pairs=[];support=[];collect={};store0={}
 for j in [2,3,4]:
  m=f==j
  support.append([j,m.sum(),len(set(b[m])),*np.bincount(phase0[m],minlength=3),len(set(b[m])&set(b[f==2]))])
 for key in ['power']+list(pool):
  common,loc=('plain','power') if key=='power' else (key,key)
  # The robust common statistic compares against the pre-window contrast profile.
  # Local detection projects away a fresh median. No post-anchor temperatures enter the references.
  def resid(z):
   ce=np.median(z-c[common]-l['hist'],axis=-1,keepdims=True)
   le=z-l[loc]
   return np.concatenate([ce,le-np.median(le,axis=-1,keepdims=True)],-1)
  e=resid(y)
  ctr=np.median(e[f==0],axis=0)
  den=np.maximum(.02,1.4826*np.median(abs(e[f==0]-ctr),axis=0))*div
  values=abs(confirm((e-ctr)/den)).max(1)
  scale=np.zeros((3,9));cut=np.zeros(3)
  for j in range(3):
   u=(f==1)&(phase0==j)
   scale[j,0]=threshold(values[u,0],b[u],.90)
   scale[j,1:]=threshold(values[u,1:].max(1),b[u],.90)
   cut[j]=threshold((values[u]/scale[j]).max(1),b[u],.95)
   st.append([key,j,scale[j,0],scale[j,1],cut[j]])
  level=scale[phase0]*cut[phase0,None]
  alert=(values>level).any(1)
  store0[key+'_level']=level
  store0[key+'_ctr']=ctr;store0[key+'_den']=den
  store0[key+'_common']=c[common]+l['hist']
  store0[key+'_local']=np.broadcast_to(l[loc],y.shape)
  for j in [2,3,4]:
   m=f==j;clean=~alert[m];bg=by(alert[m].astype(float),b[m])
   collect[key,j,'bg']=bg
   for kind,dims,truth in attacks():
    for amp in ([.5,1.,2.] if key in ['power','frozen','sgru','stcn'] else [1.]):
     for shape in (['ramp','jump','late'] if amp==1 and kind!='pair' and key in [] else ['ramp']):
      age=np.arange(1,129)
      factor=ramp if shape=='ramp' else (np.clip((age-64)/64,0,1) if shape=='late' else age>64).reshape(8,16).mean(1)
      change=amp*dims[:,None,:]*factor[None,:,None]
      ce=e[m,:,:1]
      le=e[m,:,1:]
      if kind=='all':
       u=np.concatenate([ce+change[:,:,:1][:,None],np.broadcast_to(le,(len(dims),)+le.shape)],3)
      else:
       ce=np.median((y[m]-store0[key+'_common'][m])[None]+change[:,None],axis=-1,keepdims=True)
       le=(y[m]-store0[key+'_local'][m])[None]+change[:,None]
       u=np.concatenate([ce,le-np.median(le,axis=3,keepdims=True)],3)
      z0=confirm((u-ctr)/den[m])/level[m,None,:]
      ok,al=score(z0,truth,np.ones(m.sum()),clean)
      val=ok.mean(0);rate=by(val,b[m])
      if amp==1 and shape=='ramp':collect[key,j,kind]=rate
      flag=f==1
      stage=[]
      for d in range(3):
       ix=phase0[m]==d
       stage.append(avg(val[ix],b[m][ix]) if ix.any() else np.nan)
      rows.append([key,j,kind,amp,shape,avg(alert[flag].astype(float),b[flag]),bg.mean(),sum(~clean),avg(al.mean(0),b[m]),rate.mean(),*stage])
  print(key,flush=True)
 for (key,j,metric),val in collect.items():
  for ref in ['power','frozen','sgru','stcn']:
   d=val-collect[ref,j,metric]
   pairs.append([key,j,metric,ref,len(d),sum(d>0),d.mean(),*np.quantile(np.random.default_rng(42).choice(d,(5000,len(d))).mean(1),[.025,.975])])
 for nm,rec,cols in [('joint',rows,'method period kind amp shape calibration background count any_new exact_new low recent active'),('joint_pairs',pairs,'method period metric ref runs higher delta lower upper'),('joint_cuts',st,'method phase common90 local90 multiplier'),('joint_support',support,'period windows runs low recent active shared_with_main')]:
  a=pd.DataFrame(rec,columns=cols.split())
  a.to_csv(D/('shared_'+nm+'.csv'),index=False,float_format='%.8f')
  if nm=='joint':print(a.query("amp==1 and method in ['power','frozen','sgru','stcn']").pivot(index=['method','period','background'],columns='kind',values='exact_new').round(4).to_string())
 atomic(R/'shared_joint.npz',period=f,b=b,obs=y,**store0)
 print('COMPLETE')
if __name__=='__main__':main()

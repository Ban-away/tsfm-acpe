from score13 import *
import local13 as base
def union():
 a0=np.load('runs/s12_codex/panel.npz')
 keep=(a0['fold']==2)&~np.isin(a0['g'],G[F<2])
 v=np.vstack([V,a0['w'][keep]])
 group=np.r_[G,a0['g'][keep]]
 f=np.r_[F,np.repeat(4,keep.sum())]
 assert not set(group[f<2])&set(group[f>=2])
 code=phase(inputs(v[:,:128]))[:,-1]
 base.F=f;base.G=group
 temp=v[:,:,10:];anchor=temp[:,120:128].mean(1,keepdims=True)
 y=agg(temp[:,128:]-anchor)
 mean,localy=split(y);z=cond(v)
 c={'plain':regress(z,mean)}
 l={'hist':split(temp[:,:128].mean(1,keepdims=True)-anchor)[1]}
 for key in ['power','pressure']:
  l[key]=local(v,key,8)
 for key in ['full','live']:
  cov=np.vstack([np.load(R/(pre+'_'+key+'.npz'))['out'] for pre in ['cov','bridge']]).astype(float)
  c[key]=regress(np.concatenate([z,split(cov)[0]],2),mean)
  l[key]=split(cov)[1]
 p=np.load(R/'compare.npz')
 assert np.allclose((c['full']+l['hist'])[:len(V)],p['joint_full'])
 print('reference max diff',np.max(abs((c['plain']+l['full'])[:len(V)]-p['contrast_full'])))
 assert np.allclose((c['plain']+l['full'])[:len(V)],p['contrast_full'])
 return v,y,c,l,f,code,group
def main():
 v,y,c,l,f,phase0,b=union()
 div=np.maximum(1,exposure(v)/60)
 ramp=np.arange(1,129).reshape(8,16).mean(1)/128
 rows=[];st=[];pairs=[];support=[];collect={};store0={}
 for j in [2,3,4]:
  m=f==j
  support.append([j,m.sum(),len(set(b[m])),*np.bincount(phase0[m],minlength=3),len(set(b[m])&set(g[te]))])
 for common,loc in [('plain','hist'),('plain','power'),('plain','pressure'),('full','hist'),('plain','full'),('full','full'),('live','live'),('full','power')]:
  key=common+'_'+loc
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
    for amp in ([.5,1.,2.] if key in ['plain_hist','full_full','plain_power'] else [1.]):
     for shape in (['ramp','jump','late'] if amp==1 and kind!='pair' and key in ['plain_hist','full_full','plain_power'] else ['ramp']):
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
  for ref in ['plain_hist','plain_power','plain_full','full_hist','live_live']:
   d=val-collect[ref,j,metric]
   pairs.append([key,j,metric,ref,len(d),sum(d>0),d.mean(),*np.quantile(np.random.default_rng(42).choice(d,(5000,len(d))).mean(1),[.025,.975])])
 for nm,rec,cols in [('joint',rows,'method period kind amp shape calibration background count any_new exact_new low recent active'),('joint_pairs',pairs,'method period metric ref runs higher delta lower upper'),('joint_cuts',st,'method phase common90 local90 multiplier'),('joint_support',support,'period windows runs low recent active shared_with_main')]:
  a=pd.DataFrame(rec,columns=cols.split())
  a.to_csv(D/(nm+'.csv'),index=False,float_format='%.8f')
  if nm=='joint':print(a.query("amp==1 and shape=='ramp'").pivot(index=['method','period','background'],columns='kind',values='exact_new').round(4).to_string())
 atomic(R/'joint.npz',period=f,b=b,obs=y,**store0)
 print('COMPLETE')
if __name__=='__main__':main()

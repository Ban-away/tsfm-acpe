from monitor13 import *
def exposure(v):
 # Instantaneous excursion is computed only to the bin endpoint.
 p=v[:,:,1].reshape(len(v),32,8).mean(2)
 return np.stack([np.ptp(p[:,:16+j*2],1) for j in range(1,9)],1)[:,:,None]
def controls(p):
 f=cond(w);mean,local=split(y)
 c=split(p['cond_mean128'])[0]
 for k in ['mean128','dynamic','full','mix']:
  z=split(p[k])[1]
  p['mechanical_'+k]=c+z+ridge(f,local-z)
 # Compare common correction against a plain trend summary of the same observations.
 short=inputs(w[:,:128])[:,:,3]
 dz=np.stack([short[:,-8:].mean(1)-short[:,-j:].mean(1) for j in [16,32,64,128]],1)
 aug=np.concatenate([f,np.repeat(dz[:,None,:],8,1)],2)
 p['cond_trend']=ridge(aug,mean)+split(p['mean128'])[1]
 return p
def run():
 p=controls(dict(np.load(R/'variants.npz')))
 atomic(R/'all.npz',**p)
 y0=exposure(w)
 rows=[];phase_rows=[];scores=[];gains=[];pairs=[];out={}
 ramp=np.arange(1,129).reshape(8,16).mean(1)/128
 for key in ['cond_mean128','cond_joint','cond_trend','mean128','hold','dynamic','mix','isolated','full','mechanical_mean128','mechanical_mix','mechanical_full','mechanical_dynamic']:
  r=y-p[key];loc,sd,base=reference(r)
  c,l=split(r)
  scores.append([key,*[avg(abs(v[te]).mean((1,2)),g[te]) for v in [r,c,l]]])
  for level in ([30,60,120] if key in ['cond_mean128','cond_joint','mechanical_mean128','mechanical_mix'] else [60]):
   div=sd*np.maximum(1,y0/level)
   b=abs(confirm((decomp(r)-loc)/div)).max((1,2))
   cuts=levels(b,ca)
   for rule,th in cuts.items():
    al=b>th[s]
    for j,label in enumerate(labels):
     u=te&(s==j)
     phase_rows.append([key,level,rule,label,th[j],sum(al[u]),avg(al[u].astype(float),g[u])])
    out[key,level,rule,'background']=by(al[te].astype(float),g[te])
   for name,dims,target in attacks():
    for amp in ([.5,1.,2.] if level==60 and key in ['cond_mean128','cond_joint','mechanical_mean128','mechanical_mix','dynamic'] else [1.]):
     shift=amp*dims[:,None,:]*ramp[None,:,None]
     a=confirm((decomp(r[None,te]+shift[:,None])-loc)/div[te])
     for rule,th in cuts.items():
      al=b>th[s];ok,_=score(a,target,th[s[te]],~al[te])
      val=ok.mean(0)
      pieces=[avg(val[s[te]==i],g[te][s[te]==i]) for i in range(3)]
      rows.append([key,level,rule,name,amp,avg(al[ca].astype(float),g[ca]),avg(al[te].astype(float),g[te]),avg(val,g[te]),*pieces])
      if amp==1:out[key,level,rule,name]=by(val,g[te])
 for (key,level,rule,kind),v in out.items():
  if level!=60:continue
  for ref in ['cond_mean128','mechanical_mean128']:
   d=v-out[ref,level,rule,kind]
   pairs.append([key,rule,kind,ref,d.mean(),*np.quantile(np.random.default_rng(42).choice(d,(3000,len(d))).mean(1),[.025,.975])])
 for nm,rec,cols in [('exposure',rows,'method level rule kind amplitude calibration background exact_new low recent active'),('exposure_bg',phase_rows,'method level rule phase threshold count rate'),('exposure_pairs',pairs,'method rule kind ref delta lower upper'),('ext_error',scores,'method probe common local')]:
  a=pd.DataFrame(rec,columns=cols.split())
  a.to_csv(D/(nm+'.csv'),index=False,float_format='%.8f')
  if nm=='exposure':print(a.query("level==60 and amplitude==1 and kind=='one'").round(4).to_string(index=False))
 print('COMPLETE')
if __name__=='__main__':run()

from monitor22 import *
def metric(a,fit,cal,g,kind):
 mu=np.median(a[fit],axis=0);sd=np.maximum(1.4826*np.median(abs(a[fit]-mu),axis=0),[.1,.01]+[.01]*9)
 q=score((a-mu)/sd)
 ref=np.ones(11)
 if kind!='global':
  for sl in [slice(0,2),slice(2,3),slice(3,11)]:
   v=abs(q[cal,:,sl]).max((1,2))
   ref[sl]=quantile(v,g[cal],.5 if kind=='median' else .95)
 sd=sd*ref
 assert (sd>0).all()
 v=abs(score((a-mu)/sd)).max((1,2))
 cut=quantile(v[cal],g[cal],.95) if kind!='separate' else 1.
 return mu,sd,cut,v,ref
def run():
 guard=lock('balanced')
 bg=[];inj=[];tails=[];diff=[];samples=[];stable=[]
 for h in (32,96):
  ids,w,z,y,g,f=get(h);k=h//16;tr=f==0;c=f==1;b=f==2
  out=np.load(R/('all%d.npz'%h));assert np.array_equal(out['ids'],ids)
  result={}
  for cap in (0.,.2,1.):
   P=correction(k,cap)
   for m in ['physics','multi_full0','multi_power0','multi_swap0','multi_soft0','joint_full0']:
    e=(unpack(y)-unpack(out[m]))[:,:,[0,1,3,4,5,6,7,8,9,10]]
    r=P@e;a=vec(r)
    for way in ('global','median','separate'):
     mu,sd,cut,v,ref=metric(a,tr,c,g,way)
     z0=score((a-mu)/sd)
     isbad=abs(z0[b]).max(1)>cut
     v0=meanby(v[b]>cut,g[b])
     bg.append([h,m,cap,way,*ref[[0,2,3]],cut,meanby(v[c]>cut,g[c]).mean(),v0.mean(),*[meanby(x,g[b]).mean() for x in (isbad[:,:2].any(1),isbad[:,2],isbad[:,3:].any(1))]])
     result[m,cap,way,'raw']=v0
     if m in ['physics','multi_full0'] and cap==.2:
      vals=[]
      for i in np.unique(g[c]):
       cm=c&(g!=i)
       _,_,vcut,uv,_=metric(a,tr,cm,g,way);vals.append(meanby(uv[b]>vcut,g[b]).mean())
      stable.append([h,m,way,min(vals),np.median(vals),max(vals)])
     for kind,cat,amp,offset,t in scenarios(k):
      if amp!=2 and cat=='single' and cap==1:continue
      # Score using separately updated raw histories, check operator form.
      rb=e[None,b]+offset[:,None]
      buf=rb.copy()
      for j in range(1,k):buf[:,:,j]-=cap*rb[:,:,:j].mean(2)
      assert np.allclose(buf,r[None,b]+(P@offset)[:,None])
      sc=score((vec(buf)-mu)/sd)
      want=t[:,None,:]
      match=(sc*want[:,:,None,:]>cut).any(2)
      exact=(match|(want==0)).all(2)&(v[b]<=cut)&~((abs(sc)>cut)&(sc*want[:,:,None,:]<=0)).any((2,3))
      va=meanby(exact.mean(0),g[b]);result[m,cap,way,(kind,cat,amp)]=va
      inj.append([h,m,cap,way,kind,cat,amp if cat!='mechanical' else 0,va.mean()])
      if cap==.2 and kind=='step' and cat=='single' and amp==2 and m=='multi_full0':
       for j,v1 in enumerate(meanby(exact.reshape(8,2,-1).mean(1).T,g[b]).mean(0)):
        samples.append([h,way,j+1,v1])
  for (m,cap,way,t),x in result.items():
   if m!='multi_full0' or cap!=.2 or way!='median':continue
   for ref,u,w0 in [('physics',cap,way),('multi_power0',cap,way),(m,0.,way),(m,1.,way),(m,cap,'global')]:
    key0=(ref,u,w0,t)
    if key0 in result:diff.append([h,ref,u,w0,t if t=='raw' else '_'.join(map(str,t)),*ci(x,result[key0])])
 write('balanced_bg',bg,'seconds model cap method mechanical_scale common_scale local_scale cut calibration late shaft_pressure common local')
 write('balanced_alarm',inj,'seconds model cap method shape target degrees exact')
 write('balanced_pairs',diff,'seconds baseline reference_cap reference_method task segments lower estimate reference delta low high')
 write('balanced_location',samples,'seconds method probe exact')
 write('sensitivity',stable,'seconds model method low_bg median_bg high_bg')
if __name__=='__main__':run()

from fit23 import *
from monitor22 import correction,quantile,score,vec,scenarios
def samples(h,broad=False):
 a=arrays();label=('stream' if broad else 'main')+str(h)
 p=dict(np.load(R/(label+'.npz')));ix=p.pop('idx')
 w,g,f,y,X=setup(a,ix,h)
 k=h//16
 if not broad:
  u=dict(np.load(R/('tuned%d.npz'%h)));assert np.array_equal(u.pop('idx'),ix)
  for tag in ('difference','plain','unpaired'):
   z=p['triple'].copy();z[:,:,2]=np.mean([v for key,v in u.items() if key.startswith(tag)],0);p[tag]=z
 cc=np.load(R/'safe.npz')['ridge'][ix,:k]
 v=load(a,'triple',ix,h);v0=load(a,'flat',ix,h)
 for name,Z in [('safe_physical',dfeatures(w)),('safe_joint',np.concatenate([dfeatures(w),v[:,:,2:3]-v0[:,:,2:3]],2))]:
  z=p['triple'].copy()
  z[:,:,2]=cc+ridge(Z,y[:,:,2]-cc,g,f,True,.01)[0]
  p[name]=z
 z=p['physics'].copy();z[:,:,3:]=0;p['local_zero']=z
 p['local_power']=fork(p['physics'],p['physics'],p['power'])
 p['local_triple']=fork(p['physics'],p['physics'],p['triple'])
 p['local_phys']=fork(p['triple'],p['physics'],p['physics'])
 return a,ix,w,g,f,y,X,p
def assess(h,broad,summary,paired,background,challenge,profile,roll):
 a,ix,w,g,f,y,X,p=samples(h,broad);hist=history(w)
 b=f==2;c=f==1;tr=f==0;prior=hist[:,0]==1
 k=h//16;P=correction(k,.2)
 ids=tb.time.values.astype('datetime64[s]').astype(int)
 z=(w[:,67,0]-w[:,63,0])*hist[:,2]
 common=np.isin(ix,select(a,128-h,broad))
 tag='stream' if broad else 'main'
 subgroups={'fit':tr,'cal':c,'all':b,'prior':b&prior,'quiet':b&~prior,'reversal':b&(z<0),'shared':b&common,'new_time':b&~np.isin(a['t'][ix],ids),'new_segment':b&~np.isin(g,tb.seg.values),'up':b&(w[:,67,0]>w[:,63,0]),'down':b&(w[:,67,0]<w[:,63,0])}
 if broad:subgroups['another_step']=b&(np.ptp(w[:,67:,0],axis=1)>1)
 for label,flag in subgroups.items():
  if not flag.any():continue
  vals={}
  for name,v in p.items():
   e=meanby(losses(y[flag],v[flag]),g[flag]);vals[name]=e
   summary.append([h,tag,name,label,flag.sum(),len(e),*e.mean(0)])
   if label=='shared':
    e0=meanby(losses(y[flag,:2],v[flag,:2]),g[flag])
    summary.append([h,tag,name,'same_first32',flag.sum(),len(e0),*e0.mean(0)])
  for name,refs in {'triple':['physics','power','physical_only','local_phys'],'difference':['triple','plain','unpaired','physics'],'C_joint':['triple','C_physical','wrong_ref'],'safe_joint':['triple','safe_physical'],'high':['triple'],'gated':['triple'],'triple_plus':['triple','physical_plus'],'local_triple':['physics','local_zero','local_power']}.items():
   if name not in vals or label not in ('all','prior','quiet','new_time','another_step'):continue
   for ref in refs:
    for j,key in [(2,'mean'),(3,'local'),(4,'probe')]:
     paired.append([h,tag,name,ref,label,key,*ci(vals[name][:,j],vals[ref][:,j])])
 for name in ['physics','triple','power','safe_joint','local_zero','C_joint','high','gated','physical_only','local_triple','difference','plain','unpaired']:
  if name not in p:continue
  v=p[name]
  e=np.delete(unpack(y)-unpack(v),2,axis=2)
  r=P@e
  a0=vec(r)
  mu=np.median(a0[tr],0);sd=np.maximum(1.4826*np.median(abs(a0[tr]-mu),axis=0),[.1,.01]+[.01]*9)
  s=score((a0-mu)/sd)
  scale=np.ones(11)
  for sl in [slice(0,2),slice(2,3),slice(3,11)]:scale[sl]=quantile(abs(s[c,:,sl]).max((1,2)),g[c],.90)
  sf=s/scale
  hit=abs(sf).max((1,2));cut=quantile(hit[c],g[c],.95)
  for key in ['cal','all','prior','quiet','new_time','another_step']:
   if key not in subgroups:continue
   flag=subgroups[key]
   if not flag.any():continue
   flags=abs(sf[flag]).max(1)>cut
   background.append([h,tag,name,key,flag.sum(),len(set(g[flag])),cut,*[meanby(x,g[flag]).mean() for x in (hit[flag]>cut,flags[:,:2].any(1),flags[:,2],flags[:,3:].any(1))]])
  for shape,cat,amp,offset,t in scenarios(k):
   if amp!=2 and (broad or name not in ('triple','physics','difference')):continue
   s1=score((vec(r[None,b]+(P@offset)[:,None])-mu)/sd)/scale
   want=t[:,None,:]
   correct=s1*want[:,:,None,:]>cut
   anyhit=correct.any(2)
   match=(anyhit|(want==0)).all(2)&(hit[b]<=cut)
   exact=match&~((abs(s1)>cut)&(s1*want[:,:,None,:]<=0)).any((2,3))
   challenge.append([h,tag,name,shape,cat,amp if cat!='mechanical' else 0,meanby(match.mean(0),g[b]).mean(),meanby(exact.mean(0),g[b]).mean()])
  if not broad and name in ('physics','triple','power','difference','local_zero','plain'):
   for j in range(8):
    z0=abs((y[b,:,3+j]-v[b,:,3+j])+(y[b,:,2]-v[b,:,2]))
    profile.append([h,name,j+1,meanby(z0,g[b]).mean(),meanby(abs(y[b,:,3+j]-v[b,:,3+j]),g[b]).mean()])
 if not broad:
  years=a['t'][ix].astype('datetime64[s]').astype('datetime64[Y]').astype(int)+1970
  for year in (2023,2024,2025):
   q=years==year;ff=np.where(years<year,0,2)
   # Leave the subsequent complete year out. Frozen outputs and reader specification remain unchanged.
   phys,_=stats(X,y,g,ff)
   for name in ('physics','power','triple'):
    if name=='physics':res=phys
    else:
     v=load(a,name,ix,h);res=v.copy()
     res[:,:,2]=ridge(np.concatenate([X[0],v[:,:,2:3]],2),y[:,:,2],g,ff)[0]
    roll.append([h,year-2022,name,(ff==0).sum(),len(set(g[ff==0])),sum(q),len(set(g[q])),*meanby(losses(y[q],res[q]),g[q]).mean(0)[2:]])
 print('done',h,tag)
def main():
 guard=lock('assess');rows=[[] for i in range(6)]
 for h in [32,96]:
  for broad in [False,True]:assess(h,broad,*rows)
 for data,(name,cols) in zip(rows,[('accuracy','seconds scheme model group events segments shaft pressure mean local probe'),('paired','seconds scheme model ref group target segments better estimate reference delta low high'),('background','seconds scheme model group events segments cut any mechanical common local'),('challenge','seconds scheme model shape family amplitude intended exact'),('probes','seconds model probe mae local'),('roll','seconds next_period model train train_groups events groups mean local probe')]):write(name,data,cols)
 b=dict(np.load(R/'holds.npz'));out=[]
 d=[np.load(R/('natural_net%d.npz'%j)) for j in (0,1)]
 u=np.concatenate([q['idx'] for q in d]);assert len(set(u))==len(u)
 cv=np.load(R/'continuation.npz')
 preds={k:np.concatenate([q[k] for q in d]) for k in ('flat','triple')}
 preds.update(hold=np.zeros((len(u),6)),decay=cv['hold_decay'][u],ridge=cv['hold_ridge'][u],safe=np.load(R/'safe.npz')['hold_ridge'][u])
 for h in [32,96]:
  for name,z in preds.items():
   for tag,flag in [('prior',b['prior'][u]),('quiet_sample',~b['prior'][u])]:
    hit=flag&(b['f'][u]==2)
    err=meanby(abs(b['y'][u[hit],:h//16]-z[hit,:h//16]),b['g'][u[hit]])
    out.append([h,name,tag,hit.sum(),len(err),err.mean()])
 write('natural_net',out,'seconds model group events segments mean')
 print('COMPLETE')
if __name__=='__main__':main()

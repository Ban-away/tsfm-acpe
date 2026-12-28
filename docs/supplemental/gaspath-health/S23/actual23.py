from assess23 import *
def main():
 guard=lock('real_eval')
 a=dict(np.load(R/'actual.npz'));ix=np.arange(len(a['t']))
 h=96;w,g,f,y,X=setup(a,ix,h)
 v=np.empty_like(y)
 for s in [0,1]:
  for k in range(1,7):
   z=np.load(R/('actual%d_%d.npz'%(s,k)))
   assert np.array_equal(a['t'][s::2],z['t']);v[s::2,k-1]=z['v']
 assert np.isfinite(v).all() and (w[:,:,0]==0).all()
 anchors=arrays()['t'];j=np.searchsorted(anchors,a['t'])
 near=np.minimum(abs(a['t']-anchors[(j-1).clip(0)]),abs(a['t']-anchors[j.clip(0,len(anchors)-1)]))
 qc=[];scores=[];pairs=[];alerts=[];tested=[]
 for label,ff in [('all',f),('follow',np.where((f==0)&a['off'],3,f))]:
  tr=ff==0;c=f==1;b=f==2
  phys,_=stats(X,y,g,ff)
  cal=phys.copy();cal[:,:,2]=ridge(np.concatenate([X[0],v[:,:,2:3]],2),y[:,:,2],g,ff)[0]
  data={'physics':phys,'triple':fork(cal,phys,v),'local_triple':fork(phys,phys,v),'local_zero':fork(phys,phys,np.zeros_like(v))}
  if label=='all':
   for j0 in [0,1,2]:
    for tag,flag in [('all',f==j0),('off',(f==j0)&a['off']),('follow',(f==j0)&~a['off'])]:
     pp=w[flag,:,1]
     qc.append([j0,tag,flag.sum(),len(set(g[flag])),(near[flag]>=160).sum(),np.median(np.std(pp[:,:64],axis=1)),np.median(abs(pp[:,-8:].mean(1)-pp[:,56:64].mean(1)))])
  for tag,flag in [('all',b),('off',b&a['off']),('follow',b&~a['off']),('separated',b&(near>=160)),('cal',c)]:
   for num in (2,6):
    loss={}
    for name,q in data.items():
     ll=meanby(losses(y[flag,:num],q[flag,:num]),g[flag])
     loss[name]=ll;scores.append([label,tag,num*16,name,sum(tr),len(set(g[tr])),sum(flag),len(ll),*ll.mean(0)])
    for name in ['triple','local_triple']:
     for ii,target in [(2,'mean'),(3,'local'),(4,'probe')]:
      pairs.append([label,tag,num*16,name,target,*ci(loss[name][:,ii],loss['physics'][:,ii])])
  if label=='follow':continue
  for name in ['physics','triple','local_triple']:
   e=np.delete(unpack(y)-unpack(data[name]),2,axis=2)
   P=correction(6,.2);r=P@e;v0=vec(r)
   center=np.median(v0[tr],0);scale=np.maximum(1.4826*np.median(abs(v0[tr]-center),0),[.1,.01]+[.01]*9)
   q=score((v0-center)/scale);sc=np.ones(11)
   for sl in [slice(0,2),slice(2,3),slice(3,11)]:sc[sl]=quantile(abs(q[c,:,sl]).max((1,2)),g[c],.90)
   hit=abs(q/sc).max((1,2));cut=quantile(hit[c],g[c],.95)
   for tag,flag in [('cal',c),('all',b),('off',b&a['off']),('separated',b&(near>=160))]:
    flags=abs(q[flag]/sc).max(1)>cut
    alerts.append([name,tag,flag.sum(),len(set(g[flag])),meanby(hit[flag]>cut,g[flag]).mean(),(hit[flag]>cut).mean(),*[meanby(x,g[flag]).mean() for x in (flags[:,:2].any(1),flags[:,2],flags[:,3:].any(1))]])
   for shape,cat,amp,offset,t in scenarios(6):
    if amp!=2 or cat not in ('common','single'):continue
    marks=[]
    for injection,target in zip(offset,t):
     s=score((vec(r[b]+P@injection)-center)/scale)/sc
     matched=(s*target>cut).any(1)
     exact=(matched|(target==0)).all(1)&(hit[b]<=cut)&~((abs(s)>cut)&(s*target<=0)).any((1,2))
     marks.append(exact)
    tested.append([name,shape,cat,meanby(np.mean(marks,0),g[b]).mean()])
  print('processed',label)
 write('actual_profile',qc,'fold cohort events groups separated power_sd net_change')
 write('actual',scores,'fit cohort seconds model train train_groups events groups shaft pressure mean local probe')
 write('actual_pairs',pairs,'fit cohort seconds model target segments better estimate reference delta low high')
 write('actual_alerts',alerts,'model cohort events groups confirmation pooled mechanical common local')
 write('actual_challenge',tested,'model shape family exact')
 print('COMPLETE')
if __name__=='__main__':main()

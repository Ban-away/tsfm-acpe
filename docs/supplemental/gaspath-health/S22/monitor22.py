from fit22 import *
def correction(k,cap):
 a=np.tril(np.ones((k,k)),-1)
 return np.eye(k)-cap*a/np.maximum(a.sum(1,keepdims=True),1)
def vec(e):
 m=np.median(e[...,2:],axis=-1,keepdims=True)
 return np.concatenate([e[...,:2],m,e[...,2:]-m],axis=-1)
def score(v):
 x=v[...,1:,:];y=v[...,:-1,:]
 return np.minimum(abs(x),abs(y))*np.sign(x)*(x*y>0)
def quantile(z,g,p):
 _,i,c=np.unique(g,return_inverse=True,return_counts=True)
 from fractions import Fraction
 q=Fraction(str(p))*len(c);a=Fraction(0)
 for j in np.argsort(z):
  a+=Fraction(1,int(c[i[j]]))
  if a>=q:return z[j]
 raise ValueError('quantile')
def scenarios(k):
 for kind in ['step','ramp']:
  scale=np.ones(k) if kind=='step' else (np.arange(k)+.5)/k
  for cat in ['common','single','mechanical','mixed']:
   for a in ([1,2,4] if cat in ('common','single') else [2]):
    keys=[];targets=[]
    for i in range(8 if cat in ('single','mixed') else 1):
     v=np.zeros(10);t=np.zeros(11)
     if cat=='mechanical':v[:2]=[20,3];t[:2]=1
     if cat in ('common','mixed'):v[2:]=a;t[2]=1
     if cat in ('single','mixed'):v[2+i]+=a;t[3+i]=1
     for sign in (-1,1):
      keys.append(sign*scale[:,None]*v[None,:]);targets.append(t*sign)
    yield kind,cat,a,np.stack(keys),np.stack(targets)
def main():
 guard=lock('monitor');bg=[];challenge=[];paired=[];audit=[];probes=[]
 for h in (32,96):
  ids,w,z,y,g,f=get(h);k=h//16;tr=f==0;c=f==1;b=f==2
  out=dict(np.load(R/('all%d.npz'%h)));assert np.array_equal(out.pop('ids'),ids)
  models=['physics','lagbank','multi_full0','multi_soft0','multi_role0','multi_swap0','multi_power0','multi_freeR','joint_full0','full0']
  data={}
  for cap in (0.,.2,1.):
   P=correction(k,cap)
   for label,seq in [('step',np.ones(k)),('ramp',(np.arange(k)+.5)/k)]:
    v=P@seq/seq;assert v.min()>=1-cap-1e-8
    audit.append([h,cap,label,v.min(),v[-1]])
   for m in models:
    e=np.delete(unpack(y)-unpack(out[m]),2,axis=2)
    assert e.shape[2]==10
    r=P@e
    a=vec(r)
    mu=np.median(a[tr],axis=0);sd=np.maximum(1.4826*np.median(abs(a[tr]-mu),axis=0),[.1,.01]+[.01]*9)
    q=score((a-mu)/sd);v=abs(q).max((1,2))
    limits=[(p,quantile(v[c],g[c],p)) for p in (.95,.9)]
    for p,cut in limits:
     orig=v>cut;flags=abs(q[b]).max(1)>cut
     res=meanby(orig[b],g[b]);data[m,cap,p,'raw']=res
     bg.append([h,m,cap,p,cut,meanby(orig[c],g[c]).mean(),res.mean(),*[meanby(x,g[b]).mean() for x in (flags[:,:2].any(1),flags[:,2],flags[:,3:].any(1))],meanby(abs(r[b,:,2:]).mean((1,2)),g[b]).mean()])
    for kind,cat,amp,offset,t in scenarios(k):
     s=score((vec(r[None,b]+(P@offset)[:,None])-mu)/sd)
     want=t[:,None,:]
     for p,cut in limits:
      eligible=v[b]<=cut
      hit=(s*want[:,:,None,:]>cut).any(2)
      target=(hit|(want==0)).all(2)&eligible
      exact=target&~((abs(s)>cut)&(s*want[:,:,None,:]<=0)).any((2,3))
      left=meanby(target.mean(0),g[b]);right=meanby(exact.mean(0),g[b])
      data[m,cap,p,(kind,cat,amp)]=right
      challenge.append([h,m,cap,p,kind,cat,amp if cat!='mechanical' else 0,left.mean(),right.mean()])
      if cat=='single' and p==.95 and amp==2 and kind=='step':
       per=meanby(exact.reshape(8,2,-1).mean(1).T,g[b]).mean(0)
       for j,v0 in enumerate(per):probes.append([h,m,cap,j+1,v0])
  for (m,cap,p,t),x in data.items():
   if m!='multi_full0' or p!=.95:continue
   for ref,u in [('physics',cap),('multi_power0',cap),('multi_swap0',cap),('multi_full0',0.),('multi_full0',1.)]:
    if (m,cap)==(ref,u):continue
    level=t if t=='raw' else '_'.join(map(str,t))
    paired.append([h,m,cap,ref,u,level,*ci(x,data[ref,u,p,t])])
 write('background',bg,'seconds model cap quantile cut cal late mechanical common local corrected_probe_mae')
 write('challenge',challenge,'seconds model cap quantile kind target degrees intended exact')
 write('detection_pairs',paired,'seconds model cap baseline reference_cap task segments lower estimate reference delta low high')
 write('retention',audit,'seconds cap type minimum last')
 write('location',probes,'seconds model cap probe exact')
if __name__=='__main__':main()

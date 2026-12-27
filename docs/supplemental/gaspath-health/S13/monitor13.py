from fit13 import *
from itertools import combinations
def route(p,keys,code=s):
 order=[]
 for i in range(3):
  b=tr&(code==i)
  order.append(min(keys,key=lambda k:avg(abs(y[b]-p[k][b]).mean((1,2)),g[b])))
 return np.stack([p[k] for k in order])[code,np.arange(len(g))],order
def variants():
 p=dict(np.load(R/'pred.npz'))
 for label,keys in [('switch',['isolated','full']),('mix',['isolated','full','hold','raw']),('simple',['history','hold','mean128'])]:
  p[label],order=route(p,keys)
  print(label,order)
 c,l=split(p['cond_joint'])
 p['joint_local']=c+split(p['switch'])[1]
 return p
def decomp(r):
 b=np.median(r,axis=-1,keepdims=True)
 return np.concatenate([b,r-b],-1)
def confirm(u):
 return np.where(u[...,1:,:]*u[...,:-1,:]>0,np.sign(u[...,1:,:])*np.minimum(abs(u[...,1:,:]),abs(u[...,:-1,:])),0)
def threshold(p,b,q=.95):
 ix=np.argsort(p);return p[ix[np.searchsorted(weights(b)[ix].cumsum(),q)]]
def reference(r):
 e=decomp(r);loc=np.median(e[tr],0);scale=np.maximum(.02,np.median(abs(e[tr]-loc),0)*1.4826)
 p=abs(confirm((e-loc)/scale)).max((1,2))
 return loc,scale,p
def levels(p,cal,code=s,q=.95):
 return dict(global95=np.repeat(threshold(p[cal],g[cal],q),3),phase95=np.array([threshold(p[cal&(code==i)],g[cal&(code==i)],q) for i in range(3)]))
def attacks():
 for name,num in [('one',1),('pair',2),('all',8)]:
  dims=np.array([np.isin(np.arange(8),i) for i in combinations(range(8),num)]).astype(float)
  dims=np.r_[dims,-dims]
  target=np.c_[np.zeros(len(dims)),dims]
  if num==8:target=np.c_[dims[:,0],np.zeros_like(dims)]
  yield name,dims,target
def score(u,truth,cut,clean):
 flag=np.sign(u)*(abs(u)>cut[None,:,None,None])
 nonzero=(flag!=0).any(2)
 ok=(nonzero==(truth[:,None,:]!=0)).all(2)&((flag==0)|(flag==truth[:,None,None,:])).all((2,3))
 return ok&clean,nonzero.any(2)&clean
def main():
 p=variants();atomic(R/'variants.npz',**p)
 bg=[];res=[];pair=[];check=[];stats={}
 keep=['dynamic','isolated','full','raw','uni','hold','mean128','cond_mean128','cond_hold','cond_dynamic','cond_joint','switch','mix','simple','joint_local']
 ramp=np.arange(1,129).reshape(8,16).mean(1)/128
 for key in keep:
  r=y-p[key];loc,sd,base=reference(r)
  cuts=levels(base,ca)
  for kind,th in cuts.items():
   al=base>th[s]
   for tag,mask in [('all',np.ones(len(g),bool))]+[(label,s==i) for i,label in enumerate(labels)]:
    u=te&mask;b=ca&mask
    bg.append([key,kind,tag,*th,avg(al[b].astype(float),g[b]),u.sum(),len(set(g[u])),sum(al[u]),avg(al[u].astype(float),g[u])])
   stats[key,kind,'background',0]=by(al[te].astype(float),g[te])
  for name,dims,target in attacks():
   for amp in [.5,1.,2.]:
    shift=amp*dims[:,None,:]*ramp[None,:,None]
    u=confirm((decomp(r[None,te]+shift[:,None])-loc)/sd)
    for kind,th in cuts.items():
     th=th[s[te]]
     ok,al=score(u,target,th,base[te]<=th)
     val=by(ok.mean(0),g[te]);stats[key,kind,name,amp]=val
     res.append([key,kind,name,amp,avg((base[te]>th).astype(float),g[te]),avg(al.mean(0),g[te]),val.mean()])
     if amp==1:
      for i,label in enumerate(labels):
       b=s[te]==i
       check.append([key,kind,name,label,avg(ok[:,b].mean(0),g[te][b])])
 for (k,mode,kind,amp),v in stats.items():
  for ref,setting in [(k,'global95'),('mean128',mode),('cond_mean128',mode),('isolated',mode)]:
   u=v-stats[ref,setting,kind,amp]
   lo,hi=np.quantile(np.random.default_rng(907).choice(u,(3000,len(u))).mean(1),[.025,.975])
   pair.append([k,mode,kind,amp,ref,setting,u.mean(),lo,hi])
 for fn,z,cols in [('background',bg,'method rule phase low_cut recent_cut active_cut cal_rate windows runs count rate'),('detection',res,'method rule kind amplitude background any_new exact_new'),('phase_detection',check,'method rule kind phase exact_new'),('contrasts',pair,'method rule kind amplitude ref setting delta low high')]:
  a=pd.DataFrame(z,columns=cols.split()).drop_duplicates()
  a.to_csv(D/(fn+'.csv'),index=False,float_format='%.8f')
  if fn=='detection':print(a.query('amplitude==1').pivot(index=['method','rule','background'],columns='kind',values='exact_new').round(4).to_string())
 print('COMPLETE')
if __name__=='__main__':main()

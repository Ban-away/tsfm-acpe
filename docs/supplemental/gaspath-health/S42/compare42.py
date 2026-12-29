from score42 import *
def extended():
 a=predictions();a['ridge_diff']=np.load(R/'ridge.npz')['ridge_diff'][None]
 rows=[];attention=[]
 for group in ['pre','random','single']:
  for branch in (['link','self','post','uniform'] if group=='pre' else ['link','self']):
   key=group+'_'+branch;v=[]
   for seed in [420,421]:
    b=np.load(R/f'rel_{key}_{seed}.npz')
    assert b['err']<.001 and b['train'][:,2].sum()==1
    rows.extend([[group,branch,seed,*r] for r in b['train']])
    for j,k in enumerate('TNP'):attention.append([key,seed,k,'NPT'[j],*b['weights'][j]])
    v.append(b['y'])
   a[key]=np.stack(v)
 return a,rows,attention
def supplement():
 d=data();y=d['y'];g=d['g'];p=d['p'];ids=p==2;case=d['case']
 a,rows,att=extended()
 table('relation',rows,'encoder branch seed epoch score chosen')
 table('edges',att,'method seed target source weight1 weight2 weight3')
 report=[];pairs=[];calls=[];unstable=[];seeds=[]
 rng=np.random.default_rng(4221)
 for tag,q in [('cal',p==1),('all',ids),('other',ids&~case),('moving',ids&d['move']),('disjoint',ids&(d['pos']%28==15))]:
  n=len(set(g[q]));boot=((rng.integers(0,n,size=(5000,10,1))+np.arange(3))%n).reshape(5000,30)[:,:n]
  mat={}
  for name,out in a.items():
   raw=np.stack([mean(abs(v[q]-y[q]),g[q]) for v in out]);z=raw.mean(0);b=z.mean(1)
   mat[name]=np.c_[b,z[:,:,0]]
   report.append([tag,name,q.sum(),n,*b.mean(0),*z.mean(0).T.ravel()])
   if tag=='all':
    for i,r in enumerate(raw):seeds.append([name,i+420 if len(out)>1 else 0,*r.mean((0,1))])
  if tag=='cal':continue
  for k in ['pre_link','pre_self','hidden','native']:
   for j in ['pre_link','pre_self','pre_post','pre_uniform','single_link','single_self','native','hidden','separate','inside','ridge_diff','ridge_full','gru','ewma','recent3','random_link']:
    if k==j:continue
    v=mat[k]-mat[j];l,u=np.quantile(v[boot].mean(1),[.025,.975],axis=0)
    for i,metric in enumerate(['T','N','P','T1','T3','T6']):
     pairs.append([tag,k,j,metric,v[:,i].mean(),l[i],u[i],sum(v[:,i]<0),sum(v[:,i]>0)])
 L,f,h,cost=watch(d)
 for j in [-1,*range(28,45)]:
  L,f,h,cost=watch(d,j)
  true=h(y)
  for label,mask in [('all',ids),('other',ids&~case)]:
   w=f&mask
   for name,out in a.items():
    pred=np.stack([h(z)[w] for z in out])
    for i,t in enumerate([1,3,6]):
     a1=pred[:,:,i];b1=true[w,i]
     missed=(~a1&b1).sum(1).mean();kept=(a1&~b1).sum(1).mean()
     wrong=(a1!=b1).mean(0)
     rec=[label,name,t,int(w.sum()),len(set(g[w])),b1.sum(),missed,kept,wrong.mean(),mean(wrong,g[w]).mean()]
     if j<0:calls.append(rec)
     elif i==2:unstable.append(rec)
 table('compare',report,'subset method positions groups T N P T1 T3 T6 N1 N3 N6 P1 P3 P6')
 table('diff',pairs,'subset method other measure effect lower upper improved worse')
 table('init',seeds,'method seed T N P')
 cols='subset method hour confirmed groups sustained missed false_hold wrong equal'
 table('future',calls,cols)
 b=pd.DataFrame(unstable,columns=cols.split())
 agg=b.groupby(['subset','method'])['wrong'].agg(['min','median','max']).reset_index()
 table('sensitivity',agg.values.tolist(),'subset method minimum median maximum')
if __name__=='__main__':supplement()

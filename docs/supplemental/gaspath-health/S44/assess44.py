"""Supplemental controls. Reuse the original metrics, recompute only the matched differences."""
from score44 import *
from attribute44 import Bridge,net21,rms,tensor,torch
def assess():
 h=lock('assess');d=data();g=d['g'];p=d['p'];tr=p==0;cal=p==1;Y=np.load(R/'basis.npz')['Y']
 changes=[];stats=[];curves=[];bg=[]
 for k,ref,after in [('template','internal','outside'),('random_template','random','random_out')]:
  rows=[];index=[]
  for s in SEEDS:
   f=np.load(R/f'{k}_{s}.npz');y=f['pred']
   for ep,x,*ls in f['curve']:curves.append([k,s,int(ep),x,*ls,int(ep==f['epoch'])])
   r=Y-y
   for count in [1,2]:
    lim=level(pair(r[cal,-count:]),g[cal])
    assert weights(g[cal])@score(r[cal,-count:],lim)[:,0]<=.0100001
    sel=(p==2)&d['hi']
    bg.append([k,s,count,*(weights(g[sel])@score(r[sel,-count:],lim))])
   rows.append(np.stack([abs(Y[:,-1]-np.load(R/f'{a}_{s}.npz')['pred'][:,-1]) for a in (ref,k,after)]))
  rows=np.array(rows)
  for phase,sub,f in subsets(d):
   vals=np.stack([by(z[f],g[f]) for z in rows.mean(0)])
   n=vals.shape[1];ids=np.random.default_rng(4400).integers(n,size=(5000,n))
   stats.append([k,phase,sub,int(f.sum()),n,*vals[1].mean(0)])
   for j,name in [(0,ref),(2,after)]:
    q=vals[j]-vals[1];a=rows[:,j][:,f]-rows[:,1][:,f]
    w=weights(g[f])
    for b,col in enumerate(['speed','pressure','temperature']):
     v=q[:,b]
     changes.append([name,k,phase,sub,col,n,sum(v<0),sum((a[:,:,b]@w)<0),v.mean(),*np.quantile(v[ids].mean(1),[.025,.975])])
 write('template',stats,'method phase subset n groups speed pressure temperature')
 write('template_pairs',changes,'method control phase subset metric groups lower seeds delta lo hi')
 write('template_curves',curves,'method seed epoch loss speed pressure temperature selected')
 write('template_hold',bg,'method seed blocks bg N P T rampN rampP rampT endN endP endT')
 print('done')
if __name__=='__main__':assess()

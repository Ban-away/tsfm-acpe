"""Isolate the effect of the level transfer matrix with all other coefficients fixed."""
from score42 import *
from affine42 import fit_ridge
def main():
 d=data();g=d['g'];x=d['x'];y=d['y'];test=d['p']==2;case=d['case']
 fit,penalty,_=fit_ridge(d,False)
 zero=np.zeros((1,48,3))
 G=(fit(zero+np.eye(3)[:,None,:])-fit(zero)).transpose(1,2,0)
 M=np.stack([np.diag(np.diag(t)) for t in G])
 r=np.load(R/'baseline.npz')['ridge_full'];a=x[:,-3:].mean(1)[:,None,:];v=fit(x-a)
 z=lambda m:np.einsum('hji,nhi->nhj',m,np.broadcast_to(a,r.shape))
 ga=z(G);diag=z(M)
 assert abs(v+ga-r).max()<1e-8
 A=np.load(R/'cache0.npz')['median'][None]
 B=np.stack([np.load(R/f'rel_pre_self_{i}.npz')['y'] for i in range(420,425)])
 out=dict(clear=np.zeros_like(y)[None],full=r[None],unit=(v+a)[None],diagonal=(v+diag)[None],offdiag=(v+ga-diag+a)[None],
          only=ga[None],recent=np.broadcast_to(a,r.shape)[None],native=A,native_gain=A+(ga-a),
          self=B,self_gain=B+(ga-a))
 table('transfer',[[h,k,*G[i,j]] for i,h in enumerate([1,3,6]) for j,k in enumerate('TNP')],'hour target T N P')
 metrics=[];result=[];drop=[];calibrations=[];individual=[]
 for tag,q in [('all',test),('other',test&~case),('moving',test&d['move'])]:
  for k,yhat in out.items():
   ma=np.abs(yhat[:,q]-y[q]).mean(0)
   val=mean(ma,g[q]).mean(0)
   metrics.append([tag,k,q.sum(),len(set(g[q])),*val.mean(0),*val[-1]])
 for ex in [-1,*range(28,45)]:
  L,f,h,cost=watch(d,ex)
  true=h(y);first=f&np.r_[True,(np.diff(g)!=0)|~f[:-1]]
  calibrations.append([int(ex==-1),*L,int(sum(test&f)),int(sum(test&first)),int(sum(true[test&f,2])),int(sum(true[test&first,2]))])
  for key,yhat in out.items():
   val=np.stack([h(b) for b in yhat])
   for tag,q in [('all',test&f),('other',test&f&~case),('first',test&first),('first_other',test&first&~case)]:
    for i,hr in enumerate([1,3,6]):
     if ex>=0 and hr!=6:continue
     b=val[:,q,i];t=true[q,i];bad=(b!=t).mean(0)
     row=[tag,key,hr,sum(q),len(set(g[q])),sum(t),sum(~t),(t&~b).sum(1).mean(),(~t&b).sum(1).mean(),bad.mean(),mean(bad,g[q]).mean()]
     if ex<0:
      result.append(row)
      if hr==6 and len(yhat)==5:
       for sd,e in enumerate(b):individual.append([tag,key,420+sd,len(t),sum(t),sum(t&~e),sum(~t&e),np.mean(t!=e)])
     else:drop.append([tag,ex,key,bad.mean()])
 cols='complete T P positions first stays6 first_stays6'.split()
 ct=pd.DataFrame(calibrations,columns=cols)
 vote=ct.groupby(cols).size().reset_index(name='repeats')
 table('calibration_levels',vote.values.tolist(),' '.join(cols+['repeats']))
 table('level_seeds',individual,'subset method seed points sustained missed false_hold wrong')
 table('level_mae',metrics,'subset method positions groups T N P T6 N6 P6')
 table('level_hold',result,'subset method hour points groups sustained ended missed false_hold wrong equal')
 frame=pd.DataFrame(drop,columns=['subset','omitted','method','error'])
 rows=[]
 for tag,b in frame.groupby('subset'):
  t=b.pivot(index='omitted',columns='method',values='error');assert len(t)==17
  for left,right in [('full','unit'),('full','diagonal'),('full','offdiag'),('full','only'),('only','recent'),('self_gain','self'),('native_gain','native')]:
   a=t[left]-t[right]
   rows.append([tag,left,right,len(a),a.min(),a.median(),a.max(),sum(a<0),sum(a==0),sum(a>0)])
 table('level_drop',rows,'subset method other checks minimum median maximum improved tied worse')
 print('identity max error',abs(v+ga-r).max())
if __name__=='__main__':main()

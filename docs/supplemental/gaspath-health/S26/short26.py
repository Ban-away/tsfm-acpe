"""Evaluate short responses at two fixed block ends on the synchronized sample."""
from common26 import *
from fit23 import setup,ridge,stats
def calculation():
 guard=lock('short')
 src=R/'aligned.npz';d=dict(np.load(src));w=d['w'];g=d['g'];f=d['f'];t=d['t']
 w0,ygroup,fold,y,X=setup(d,np.arange(len(g)),96)
 assert np.array_equal(g,ygroup) and np.array_equal(f,fold)
 assert all(len(set(g[f==p]))==n for p,n in enumerate([28,17,30]))
 u=[1,5];Y=y[:,u];F=tuple(z[:,u] for z in X)
 del w0
 # Test that first readout never uses the second endpoint.
 q={'w':w[:19].copy(),'f':f[:19],'g':g[:19]};q['w'][:,96:,1:]+=200
 ft=setup(q,np.arange(19),96)[-1]
 assert all(np.allclose(x[:19,1],y0[:,1]) for x,y0 in zip(X,ft))
 base,_=stats(F,Y,g,f)
 predictions={'linear':base,'hold':base.copy()}
 predictions['hold'][:,:,3:]=0
 for name in ['power','triple','dual','reverse']:
  v=np.empty_like(Y)
  for j,k in enumerate([2,6]):
   for card in [0,1]:
    p=np.load(R/(name+str(k)+'_'+str(card)+'.npz'))
    assert np.array_equal(p['t'],t[card::2]);v[card::2,j]=p['v']
  ans=base.copy()
  ans[:,:,2]=ridge(np.concatenate([F[0],v[:,:,2:3]],2),Y[:,:,2],g,f)[0]
  ans[:,:,3:]=v[:,:,3:]
  assert abs(ans[:,:,3:].sum(2)).max()<1e-4 and np.isfinite(ans).all()
  predictions[name]=ans
 rows=[];comp=[];raw={}
 for name,v in predictions.items():
  err=Y-v
  raw[name]=err
  assert np.allclose(err[:,:,:2],(Y-base)[:,:,:2])
 for p in (1,2):
  for key,sel in [('all',f==p),('small',(f==p)&(d['power']<60)),('moving',(f==p)&(d['power']>=60))]:
   for k,h in enumerate([32,96]):
    L={}
    for name,val in raw.items():
     u=val[sel,k]
     l=by(np.column_stack([abs(u[:,:3]),abs(u[:,3:]).mean(1),abs(u[:,3:]+u[:,2:3]).mean(1)]),g[sel])
     rows.append([p,key,h,name,len(u),len(l),*l.mean(0)])
     L[name]=l
    for new,b in [('power','hold'),('power','linear'),('triple','power'),('dual','triple'),('dual','reverse'),('dual','power')]:
     for j,col in enumerate(('mean','local','total'),2):
      delta=L[new][:,j]-L[b][:,j]
      comp.append([p,key,h,new,b,col,len(delta),sum(delta<0),delta.mean(),*interval(delta)])
 write('dynamic',rows,'fold stratum horizon method points groups speed pressure mean local total')
 write('dynamic_gain',comp,'fold stratum horizon method baseline metric groups improved difference low high')
 save(R/'short.npz',i=d['i'],movement=d['power'],**raw)
 print('COMPLETE short')
if __name__=='__main__':calculation()

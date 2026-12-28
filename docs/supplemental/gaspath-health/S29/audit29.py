"""Audit of condition perturbations, a selected real trajectory, and overlap in the two references."""
from score29 import *
def direction(y,arr,inc,sign):
 e=sign*(y+inc-arr[:,:,0]);q=arr[:,:,1]
 return (e>q).any(1)&(e>=-q).all(1)
def main():
 lock=guard('audit')
 w,g,f,t=load();late=np.flatnonzero(f==2)
 amp=np.array([.5,2*88/96]);evt=[];stress=[];joint=[];saved={}
 for card in (0,1):
  path=label(card)
  o=np.load(R/f'stress{card}.npz');ix=o['ix'];r=g[ix]
  assert np.isin(ix,late).all() and set(r)==set(g[late])
  e=o['event'];y=o['y'];obs=o['obs']
  assert e.shape==(7,2,6) and np.isfinite(e).all()
  for m,name in enumerate(('fixed','query','ridge')):
   out=e[:,:,2*m:2*m+2]
   for i,offset in enumerate(o['offset']):
    z=out[i];u=obs[i];res=u-z[:,0];hit=np.abs(res)>z[:,1]
    evt.append([path,name,offset,*u,*z[:,0],*res,*z[:,1],*hit.astype(int)])
   b=o['base'][:,:,2*m:2*m+2];mod=o['mod'][:,:,:,2*m:2*m+2]
   clean=(abs(y-b[:,:,0])<=b[:,:,1]).all(1)
   scores=[~clean];answers=[]
   for sign in (-1,1):
    answers.append(direction(y,b,amp*sign,sign)&clean)
   scores.extend([np.mean(answers,0),np.all(answers,0)])
   for relation in (1,-1):
    out=[]
    for j,ds in enumerate((-1,1)):
     sg=relation*ds
     out.append(direction(y,mod[j],amp*sg,sg)&clean)
    scores.extend([np.mean(out,0),np.all(out,0)])
   scores.append(np.mean([((abs(y-u[:,:,0])>u[:,:,1]).any(1)&clean) for u in mod],0))
   scores.extend([np.mean(abs(mod[:,:,-1,i]-b[:,-1,i]),0) for i in range(2)])
   v=by(np.column_stack(scores),r)
   a=v[:,3]-v[:,5]
   stress.append([path,name,len(r),len(v),*v.mean(0),a.mean(),*ci(a)])
   if card==0:assert abs(a).max()<1.e-6
  base=np.load(R/f'base{card}.npz')
  for name,mu,s in options(card):
   if name not in ('fixed','ridge','query','plain','uniform'):continue
   u=base['y'][:len(g)]-mu[:len(g)]
   _,k,q=fitcut(u,s[:len(g)],g,f==1)
   saved[path,name]=(u[late],q[late])
 for name in ('fixed','ridge','query','plain','uniform'):
  ep,qp=saved['P',name];em,qm=saved['M',name]
  for case in ('record','plus','minus'):
   if case=='record':
    a=(abs(ep)>qp).any(1);b=(abs(em)>qm).any(1)
   else:
    j=4 if case=='minus' else 5
    a,b=[rates(e,q,amp/2,2.)[:,j]>0 for e,q in [(ep,qp),(em,qm)]]
   v=by(np.column_stack([a&b,a&~b,b&~a,~a&~b]),g[late])
   assert np.allclose(v.sum(1),1)
   joint.append([name,case,*v.mean(0)])
 write('event',evt,'path method offset_s change32 change96 predicted32 predicted96 residual32 residual96 cut32 cut96 alarm32 alarm96')
 write('stress',stress,'path method points groups background temp_hit temp_both same_hit same_both opposite_hit opposite_both shaft_only abs_mu96_shift abs_cut96_shift delta_hit low high')
 write('agreement',joint,'method scenario shared p_only m_only neither')
 print('COMPLETE audit')
if __name__=='__main__':main()

"""Inverse consistency of the ramp explanation. Read-only with respect to checkpoints."""
from score29 import *
def interval(e,q,p):
 assert np.all(p>0)
 return np.max((e-q)/p,axis=1),np.min((e+q)/p,axis=1)
def main():
 lock=guard('resolution')
 g,f,t,y,sets,amp,hist=splitdata()
 p=np.array([.25,88/96]);A=2.
 tab=[];part=[];pairs=[];case=[]
 for card in (0,1):
  path=label(card)
  for m,u,s in options(card):
   if m not in ('ridge','query','fixed','plain','uniform','standalone','dense','external'):continue
   e=y-u;pk,k,q=fitcut(e,s,g,f==1)
   clean=(abs(e)<=q).all(1);lo,hi=interval(e,q,p)
   assert np.array_equal(clean,(lo<=0)&(hi>=0))
   z=rates(e,q,p,A);both=z[:,2].astype(bool)
   assert np.array_equal(clean&(lo>-A)&(hi<A),both)
   for a in [-A,A]:
    l,r=interval(e+a*p,q,p)
    assert np.all(l[clean]<=a+1.e-10) and np.all(r[clean]>=a-1.e-10)
    assert np.array_equal(clean&~((l<=0)&(r>=0)),z[:,4+int(a>0)].astype(bool))
   r0=(q/p).min(1);safe=2*r0<A;null=r0>=A
   # Directly check overlap at the midpoint. For these radii no tie is observed.
   assert np.array_equal(safe,(p*A/2>q).any(1))
   assert (both[safe]==clean[safe]).all()
   close=(lo<=hi)&~clean;conflict=lo>hi
   assert np.array_equal(close|conflict,~clean)
   data=np.column_stack([~clean,both,clean&~both,close,conflict,safe,clean&safe,~safe&~null,null])
   for key in ('cal','late','separate','strong','mild','moving_grid','small_grid'):
    ix=sets[key];r=g[ix];b=by(data[ix],r)
    assert np.allclose(b[:,:3].sum(1),1)
    tab.append([path,m,key,len(ix),len(b),*b.mean(0),np.median(r0[ix]),np.median(2*r0[ix])])
    for name,mask in [('zero_blind',null),('dependent',~safe&~null),('separated',safe)]:
     a=ix[mask[ix]]
     if len(a):
      wt=counts(g[ix])[mask[ix]];wt=wt/wt.sum()
      part.append([path,m,key,name,len(a),len(set(g[a])),wt@(~clean[a]),wt@both[a]])
   a=sets['mild'];b=sets['strong'];ids=np.intersect1d(g[a],g[b])
   d0=np.column_stack([abs(e[:,1]),q[:,1],~clean,both,safe])
   points=[]
   for ix in [a,b]:
    points.append(by(d0[ix][np.isin(g[ix],ids)],g[ix][np.isin(g[ix],ids)]))
   for j,item in enumerate(('mae96','cut96','background','both','separated')):
    diff=points[1][:,j]-points[0][:,j]
    pairs.append([path,m,item,len(ids),points[0][:,j].mean(),points[1][:,j].mean(),diff.mean(),*ci(diff)])
 ev=pd.read_csv(D/'event.csv')
 for shape,profile in [('ramp',p),('step',np.ones(2))]:
  e=ev[['residual32','residual96']].values;q=ev[['cut32','cut96']].values
  lo,hi=interval(e,q,profile)
  for j,row in ev.iterrows():
   status='outside' if lo[j]>hi[j] else ('unresolved' if lo[j]<=0<=hi[j] else ('positive' if lo[j]>0 else 'negative'))
   case.append([row.path,row.method,int(row.offset_s),shape,status,lo[j],hi[j]])
 write('resolution',tab,'path method cohort points groups background both unresolved compatible_alert conflict separated covered_separated dependent zero_blind median_r0 median_all')
 write('parts',part,'path method cohort category points groups conditional_background conditional_both')
 write('within',pairs,'path method metric groups mild strong delta low high')
 write('example',case,'path method offset_s shape status left right')
 print('COMPLETE resolution')
if __name__=='__main__':main()

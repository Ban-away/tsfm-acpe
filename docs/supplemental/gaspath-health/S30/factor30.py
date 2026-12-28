"""Paired substitutions of the response map and history used to update the reference."""
from risk30 import *
def main():
 lock=guard('factor');d=data();x=Design(d);j=x.j
 C={name:b for name,b,w in extension(d,j) if name in ('odd','dridge','smallnet','oddrandom')}
 C={'none':np.zeros_like(C['odd']),**C}
 W={'strict':np.load(S/'Bweights.npz')['strict'],'thermal':next(extension(d,j))[2]}
 m=x.l;g=x.grp[m];ii,gg,p,h=x.rows[72];sign=np.array([-1.,1.])[:,None,None]
 common=x.cutoff(x.score(x.raw(C['none'],W['strict'])))
 rows=[];effects=[];vals={}
 for mode,w in W.items():
  delta=p-(w[ii]*h).sum(-1)
  for key,b in C.items():
   y=x.raw(b,w);z=x.score(y);orig=z[ii]
   score=consecutive(y[ii][None]+sign*2*delta,np.broadcast_to(y[ii[:,0]-1],(2,len(ii))))
   for rule,q in [('own',x.cutoff(z)),('common',common)]:
    quiet=(abs(orig[:,:144])<=q).all(1)
    good=((sign*score>q)&(abs(orig)[None]<=q))
    clean=by(quiet*run(good[:,:,:144],6).mean(0),gg)
    r,_=x.experiment(z,y,w,72,2.,q)
    items={'mae':by(abs(y[m]),g),'increment':by(abs(y-np.roll(y,1))[m],g),
     'background':by(abs(z[m])>q,g),'plateau':r[:,3],'both':r[:,4],'reverse':r[:,7],'clean6':clean}
    rows.append([mode,key,rule,q,*[u.mean() for u in items.values()]])
    vals[mode,key,rule]=items
 for rule in ['own','common']:
  for mode in W:
   for key in C:
    ctrls=[('strict',key)] if mode=='thermal' else []
    if key=='odd':ctrls.extend((mode,ref) for ref in C if ref!=key)
    for wm,ck in ctrls:
     for field,v in vals[mode,key,rule].items():
      z=v-vals[wm,ck,rule][field]
      effects.append([mode,key,wm,ck,rule,field,len(z),sum(z<0),z.mean(),*ci(z)])
 write('factor',rows,'history response rule threshold '+' '.join(items))
 write('factor_effect',effects,'history response base_history base_response rule metric groups negative delta low high')
if __name__=='__main__':main()

"""Paired-clock checks. No change in dynamic data can reset the long reference."""
from seconds_data30 import *
from valid30 import qualify
from replay30 import Design,methods
from thermal30 import extension
from itertools import chain
def pool(a,s,Y,base,p):
 x,c=normalized(a)
 ans={'linear':base,'native':Y-s['power'][:,1,2],'weighted':Y-s['triple'][:,1,2]}
 for k in ['paired','direct','mlp','one']:
  raw=np.stack([np.load(R/f'j_{k}_{sd}.npz')['delta'].astype(float) for sd in seeds])
  ans[k]=base+raw.mean(0)
  if k=='paired':
   for sd,v in zip(seeds,raw):ans[k+str(sd)]=base+v
 for m,X in [('drivers',x),('paired_ridge',np.column_stack([x,p]))]:
  ans[m]=base+regression(X,Y-base,a['g'],a['f'])
 return ans
def threshold(v,c):return np.quantile(abs(v[c]),.99,method='higher')
def test(a,s,Y,base,p):
 pred=pool(a,s,Y,base,p)
 r={};values={};rows=[];comp=[];caps=[]
 f,g,w=a['f'],a['g'],a['w']
 power=w[:,-8:,1].mean(1)-w[:,56:64,1].mean(1)
 assert np.allclose(abs(power),a['power'])
 # Same measurement-only ramp as S29. It starts after the last history sample.
 for key,u in pred.items():
  e=Y-u;r[key]=e;c=f==1;k=threshold(e,c)
  ok=abs(e)<=k;test=np.column_stack([ok&(sg*e+2*88/96>k) for sg in (-1,1)])
  for name,sel in [('all',f==2),('moving',(f==2)&(abs(power)>=60)),('small',(f==2)&(abs(power)<60)),('large',(f==2)&(abs(power)>=150)),('up',(f==2)&(power>=60)),('down',(f==2)&(power<=-60)),('cal',f==1)]:
   gg=g[sel];z=by(np.column_stack([abs(e),e**2,e,~ok,test.mean(1),test.all(1)])[sel],gg)
   rows.append([key,name,sum(sel),len(z),k,*z.mean(0),abs(e[sel]).mean(),*ci(z[:,0])]);values[key,name]=z
   if key=='paired':
    caps.append([name,len(z),*np.quantile(abs(p[sel,1]-p[sel,0]),[.1,.5,.9]),np.median(abs(u[sel]-base[sel]))])
 for sub in ['all','moving','small','large','up','down']:
  for ctrl in ['linear','native','weighted','direct','mlp','one','drivers','paired_ridge']:
   for metric,j in [('mae',0),('background',3),('both',5)]:
    z=values['paired',sub][:,j]-values[ctrl,sub][:,j]
    comp.append([sub,ctrl,metric,len(z),sum(z<0),z.mean(),*ci(z)])
 write('short',rows,'method group points groups threshold mae mse signed background hit both pooled_mae low high')
 write('shortdiff',comp,'group control metric groups negative delta low high')
 write('condition',caps,'group groups q10 median q90 median_head')
 return r
def joint(d,a,r):
 x=Design(d);j=x.j;gg=x.grp;idx=np.searchsorted(a['i'],j)
 assert np.array_equal(a['i'][idx],j) and (a['g'][idx]==gg).all()
 keep,_=qualify(d)
 rows=[];trial=[]
 for name,b,w in chain(methods(d,j),extension(d,j)):
  if name not in ('split','odd','odd_only','old_strict','fixed','rolling','old_bounded','dridge'):continue
  y=x.raw(b,w);z=x.score(y);q=x.cutoff(z);slow=abs(z)>q
  for fast in ('linear','native','paired','mlp','paired_ridge'):
   e=r[fast][idx];k=threshold(e,x.c);short=abs(e)>k
   scale=np.maximum(abs(z)/q,abs(e)/k)
   mult=threshold(scale,x.c)
   for label,m in [('full',x.l),('stable',x.l&keep[j]),('cal',x.c)]:
    v=by(np.column_stack([short,slow,short&slow,short|slow,scale>mult])[m],gg[m])
    rows.append([fast,name,label,sum(m),len(v),q,k,mult,*v.mean(0),(scale[m]>mult).mean()])
   if fast not in ('paired','native'):continue
   # Only unchanged slopes on the constant plateau are used for joint response rates.
   # The two-sided temperature ramp on the fast clock is NOT added in these tests.
   ii,g,prof,history=x.rows[72];ix=ii[:,144:288]
   assert (prof[144:288]==1).all()
   from replay30 import consecutive
   dy=prof-(w[ii]*history[None]).sum(2)
   for lab,factor in [('separate',1.),('union',mult)]:
    ok=scale[ix]<=factor
    out=[]
    for sg in (-1,1):
     alt=consecutive(y[ii]+sg*2*dy,y[ii[:,0]-1])[:,144:288]
     out.append((sg*alt>factor*q)&ok)
    both=np.logical_and(*out)
    v=by(np.column_stack([np.mean(out,(0,2)),both.mean(1),ok.mean(1)]),g)
    trial.append([fast,name,lab,len(ii),len(v),*v.mean(0)])
 write('coupled',rows,'fast slow cohort points groups slow_cut fast_cut joint_factor fast_bg slow_bg common either adjusted pooled_adjusted')
 write('coupled_trials',trial,'fast slow rule trials groups plateau both clean')
def main():
 lock=guard('pair');a,s,Y,base,h,p=build()
 r=test(a,s,Y,base,p);joint(data(),a,r)
 print('COMPLETE aligned')
if __name__=='__main__':main()

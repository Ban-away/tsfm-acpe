"""An additional quality indicator, without being given the injection onset.
The change scan compares the two seconds just before and after each possible split.
"""
from alarm26 import *
def scan(u):
 z=(u[:,1:]+u[:,:-1])*.5
 # Consecutive two-second means. Input contains two seconds before the response interval.
 v=z[:,2:]-z[:,:-2]
 return v-v.mean(2,keepdims=True)
def main():
 guard=lock('quality')
 a=data();L=dict(np.load(R/'reference.npz'));s=dict(np.load(R/'short.npz'));j=L['j']
 g=a['grp'][j];f=a['period'][j];age=a['step'][j];idx=np.searchsorted(s['i'],j)
 valid=age>=51;c=valid&(f==1);b=valid&(f==2)
 aligned=np.load(R/'aligned.npz')
 meta={'f':aligned['f'],'g':aligned['g'],'power':s['movement']}
 tr=dict(np.load(S/'trials.npz'));sel=np.flatnonzero(tr['a'][:,2]==72)
 ii=np.array([np.flatnonzero(tr['k']==k) for k in sel]);loc=np.searchsorted(j,tr['j'][ii])
 q=loc[:,144:288].ravel();groups=g[q];active=meta['power'][idx]>=60
 sec=aligned['w'][idx,62:,-8:];u=scan(sec)
 assert u.shape==(len(j),95,8)
 peak=abs(u).max((1,2))
 dat=[];bg=[];total=[]
 for method in ('quality','power','dual','linear'):
  if method=='quality':
   z=peak[:,None]
  else:
   err=s[method];h=normalize(meta,err)[idx]
   d=err[idx]/h
   v=slow(L['transport']);pr=np.roll(v,1,axis=0)
   z=np.column_stack([quick(d),levels(two(v,pr)),peak])
  sc=percentile(z[c],g[c]);cut=sc*percentile((z/sc).max(1)[c,None],g[c])[0]
  flags=(z>cut).any(1)
  for label,r in [('cal',c),('late',b),('changing',b&active),('small',b&~active)]:
   bg.append([method,label,r.sum(),len(set(g[r])),by(flags[r],g[r]).mean(),sum(flags[r]),sum(peak[r]>cut[-1]),cut[-1]])
  if method!='quality':
   P=tr['p'][ii];gain=P[:,:,-1]-np.einsum('ijk,ijk->ij',P[:,:,:-1],L['W'][loc])
   x=gain[:,144:288].ravel();y=gain[:,143:287].ravel()
   common=[]
   for sign in (-1,1):
    level=two(v[q,0]+2*sign*x,pr[q,0]+2*sign*y)
    common.append((~flags[q])&(level*sign>cut[4]))
   total.append([method,'plateau',by(np.mean(common,0),groups).mean()])
  for shape,onset,n in [('step',0,1),('delayed',39,1),('rise16',0,16),('ramp',0,96)]:
   pulse=np.clip((np.arange(-2,96)-onset+1)/n,0,1)
   patch=np.array([pulse[18:34].mean(),pulse[82:].mean()])
   res=[]
   for probe in range(8):
    for sign in [-1,1]:
     inc=2*sign*np.eye(8)[probe]
     delta=scan((pulse[:,None]*inc)[None])[0]
     p=u[q]+delta
     route=sign*p[:,:,probe]
     flag=route.max(1)>cut[-1]
     local=(abs(p).max(1)>cut[-1])
     if method!='quality':
      other=d[q,:,3:]+(patch[:,None]*(inc-inc.mean()))[None]/h[q,:,3:]
      flag=flag|((sign*other[:,:,probe]).max(1)>cut[3])
      local|=abs(other).max(1)>cut[3]
     add=flag&~flags[q];res.append(np.column_stack([add,add&(local.sum(1)==1)]))
   val=np.mean(res,0)
   for label,select in [('all',np.ones(len(q),bool)),('changing',active[q]),('small',~active[q])]:
    dat.append([method,shape,label,select.sum(),len(set(groups[select])),*by(val[select],groups[select]).mean(0)])
 write('abrupt',dat,'model shape stratum points groups local_detect unique_dynamic')
 write('abrupt_bg',bg,'model cohort points groups balanced hits local_hits local_cut')
 write('abrupt_level',total,'model shape directional')
 print('COMPLETE quality')
if __name__=='__main__':main()

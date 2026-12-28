"""Additional test of the purely geometric mechanism on half-hour observations."""
from base27 import *
from alarm26 import two,slow
from eval27 import get_scale
def mad7(r):
 keep=np.stack([np.delete(np.arange(8),k) for k in range(8)])
 p=r[...,keep]
 return np.median(abs(p-np.median(p,axis=-1,keepdims=True)),axis=-1)*1.4826
def metric(v,prev,name,floor):
 def standard(x):
  if name=='fixed':return x
  if name=='rms':s=np.sqrt(get_scale(x)**2-.08**2+floor**2+1e-10)
  elif name=='robust':s=np.hypot(mad7(x),floor)
  else:raise KeyError
  return x/s
 return two(standard(v),standard(prev))
def main():
 guard=lock('long')
 L=dict(np.load(O/'reference.npz'));j=L['j'];a=data()
 f=a['period'][j];g=a['grp'][j];age=a['step'][j];c=(f==1)&(age>=51);b=(f==2)&(age>=51)
 tr=dict(np.load(S/'trials.npz'));sel=np.flatnonzero(tr['a'][:,2]==72)
 ii=np.array([np.flatnonzero(tr['k']==k) for k in sel]);P=tr['p'][ii];loc=np.searchsorted(j,tr['j'][ii])
 q=loc[:,144:288].ravel();groups=g[q];gain=P[:,:,-1]-np.einsum('ijk,ijk->ij',P[:,:,:-1],L['W'][loc])
 assert (j[loc]==tr['j'][ii]).all() and (g[q]==g[q-1]).all()
 # Scale floor from the earlier, within-run first-day centered fit residuals, not from late labels.
 prev0=a['step']>=48;G=a['grp'];Z=a['z'];T=a['temp']
 U=np.column_stack([Z,T]);V=np.vstack([(U[G==p]-U[G==p].mean(0))/np.sqrt(sum(G==p)) for p in np.unique(G[a['period']==0])])
 B=np.linalg.solve(V[:,:3].T@V[:,:3]+np.eye(3)*.001,V[:,:3].T@V[:,3:])
 C=T-Z@B
 E=C-C[np.arange(len(G))[:,None]-a['step'][:,None]+np.arange(48)].mean(1)
 assert np.allclose(E[j],L['first'])
 fitted=slow(E[(a['period']==0)&prev0])[:,1:]
 floor=np.median(abs(fitted))
 rows=[];detail=[]
 for base in ('first','bounded','transport'):
  v=slow(L[base])[:,1:];pr=np.roll(v,1,axis=0)
  alpha=gain if base!='first' else P[:,:,-1]
  x=alpha[:,144:288].reshape(-1,1);y=alpha[:,143:287].reshape(-1,1)
  for method in ('fixed','rms','robust'):
   score=abs(metric(v,pr,method,floor)).max(1)
   cut=percentile(score[c,None],g[c])[0];alarm=score>cut
   for amp in (1,2,4):
    obs=[]
    for probe in range(8):
     rates=[]
     for sign in (-1,1):
      delta=sign*amp*(np.eye(8)[probe]-.125)
      s=metric(v[q]+x*delta,pr[q]+y*delta,method,floor)
      ok=~alarm[q]&(sign*s[:,probe]>cut)
      rates.append(np.column_stack([ok,ok&((abs(s)>cut).sum(1)==1)]))
     obs.append(np.mean(rates,0))
    a1=by(np.mean(obs,0),groups)
    rows.append([base,method,amp,floor,cut,by(alarm[c],g[c]).mean(),by(alarm[b],g[b]).mean(),alarm[b].sum(),*a1.mean(0),*interval(a1[:,1])])
 write('long',rows,'reference method amplitude floor threshold calibration background hits direction unique low high')
 print('COMPLETE long-term')
if __name__=='__main__':main()

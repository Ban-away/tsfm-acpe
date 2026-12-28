from base21 import *
def trials(d):
 rows=[];g=d['grp'];step=d['step']
 for id0 in np.unique(g[d['period']==2]):
  start=np.flatnonzero(g==id0)[0];n=(g==id0).sum()
  for hours in (0,24,72,168):
   l=hours*2+192
   for off in range(96,n-l+1,l+48):
    rows.append([start+off,l,hours,id0,off])
 a=np.array(rows,dtype=int)
 assert np.all(g[a[:,0]+a[:,1]-1]==a[:,3]) and (step[a[:,0]]>=96).all()
 return a
def perturb(d):
 a=trials(d)
 r=[];pos=[];mid=[];keys=[]
 # Include previous 48 undisturbed readings for every trial.
 for k,(start,l,hours,g,off) in enumerate(a):
  t=np.arange(l)
  p=np.minimum(1,(t+.5)/max(1,hours*2)) if hours else np.ones(l)
  p[l-48:]=0
  r.append(np.lib.stride_tricks.sliding_window_view(np.r_[np.zeros(48),p],49))
  pos.append(start+t);mid.append(k+0*t);keys.append(t)
 return a,np.concatenate(pos),np.vstack(r),np.concatenate(mid),np.concatenate(keys)
def base(d,j):
 prev=j[:,None]+np.arange(-48,0)
 assert (d['grp'][prev]==d['grp'][j,None]).all() and (d['step'][prev]==d['step'][j,None]+np.arange(-48,0)).all()
 cost=((d['dist'][prev]-d['dist'][j,None])**2).sum(2)
 q=np.exp(-.5*np.minimum(80,cost))
 return prev,q/q.sum(1,keepdims=True)
def simple(d,j,history=None):
 prev,q=base(d,j)
 v=d['err'][prev]
 if history is not None:v=v+history
 out={'fixed':np.zeros(len(j)),'rolling':v.mean(1),'mix25':.25*v.mean(1),'kernel':(q*v).sum(1),'kernel_trend':(q*transform(v)).sum(1)}
 return out
def shift_key(amp):return 'p'+str(amp) if amp>0 else 'n'+str(-amp)
def main():
 lock=guard('trials')
 d=load()
 a,j,p,k,t=perturb(d)
 rows=[]
 for h in (0,24,72,168):
  m=a[:,2]==h
  rows.append([h,m.sum(),len(set(a[m,3])),sum(m&(a[:,4]==96)),sum(m&d['case'][a[:,0]]),sum(m&d['move'][a[:,0]])])
 write('trials',rows,'hours trials segments first case_trials moving_start')
 cache('trials',a=a,j=j,p=p,k=k,t=t)
 ix=np.flatnonzero((d['period']>0)&(d['step']>=48))
 out=simple(d,ix)
 for amp in [-4,-2,2,4]:
  v=simple(d,j,p[:,:48]*amp)
  for key,val in v.items():out[key+'_'+shift_key(amp)]=val
 cache('simple',ix=ix,**out)
 print('COMPLETE',len(j),len(ix))
if __name__=='__main__':main()

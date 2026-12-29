from separate38 import *
def quantile(x,g):
 _,inv,n=np.unique(g,return_inverse=True,return_counts=True)
 w=1/n[inv]/len(n)
 idx=x.argsort()
 return x[idx[np.searchsorted(w[idx].cumsum(),.99-1.e-12)]]
def shape(x,y):
 return np.maximum(np.minimum(x,y),np.minimum(-x,-y))
def main():
 a,begin,r=arrays();y=a['Y'];p=a['p'];s=a['i']
 base=statics(a);q=base[1];v=a['guide'][:,-30:].mean(1)
 coef=init(a,begin,r,28)[1];early=init(a,begin,r,13)[1][2][-1]
 end=begin[28];g=r[:end];w=1/np.bincount(g)[g]/28
 def remove(x):
  z=x[:end]
  return z-np.vstack([z[g==i].mean(0) for i in range(28)])[g]
 A=remove(q);B=remove(v[:,None]);C=A.T*w
 u=np.linalg.solve(C@A,C@B);rv=v[:,None]-q@u
 ix=np.flatnonzero((s>=49)&(p>0));cal=p[ix]==1;te=p[ix]==2
 gc=r[ix[cal]];gt=r[ix[te]]
 assert len(gc)==7162 and len(gt)==16611
 variables=['temperature','speed','pressure','coupled01','coupled02']
 rows=[];cuts=[];validation=[]
 for ctrl in (False,True):
  k=3 if ctrl else 1
  phase=y-base[k]@coef[k]
  assert np.allclose(np.load(R/'add0.npz')[labels[k]+'_none'],phase,rtol=0,atol=1e-8)
  for four in (False,True):
   model=('corrected' if ctrl else 'plain')+('_four' if four else '_three')
   raw=np.c_[phase,rv] if four else phase
   old=errors(raw,begin,r,ix-1,'previous');now=errors(raw,begin,r,ix,'previous')
   score=shape(old,now)
   lim=np.array([quantile(z,gc) for z in score[cal].T])
   assert lim.min()>0
   joint=quantile((score[cal]/lim).max(1),gc)
   bound=lim*joint
   bg=(score>bound).any(1)
   bc=means(bg[cal],gc).mean()
   assert bc<=.010001
   for vnum,val in enumerate(bound):cuts.append([model,vnum,lim[vnum],joint,val])
   alarm=bg[te];hit=[]
   for j,name in enumerate(variables):
    keep=[];speed=[]
    for sign in (-1,1):
     amp=0. if j<3 else sign*(.1 if j==3 else .2)
     inc=np.diag([1.,20.,5.])[j]*sign if j<3 else amp*early
     add=np.r_[inc,amp] if four else inc
     diff=np.tile(add,(len(y),1))
     if ctrl and amp:
      diff[:,:3]-=(statics(a,amp)[k]-base[k])@coef[k]
     # Each segment is replayed separately. Previous segment reference is unperturbed.
     changed=raw+diff
     du=changed[ix[te]]-raw[ix[te]]
     dv=changed[ix[te]-1]-raw[ix[te]-1]
     direction=np.sign(add);selected=direction!=0
     ok=(np.minimum((now[te]+du)*direction,(old[te]+dv)*direction)>bound)&selected
     keep.append(means((~alarm)&ok.any(1),gt).mean())
     speed.append(means((~alarm)&ok[:,1],gt).mean())
    hit+=[np.mean(keep)]
    if j>=3:hit+=[np.mean(speed)]
   rows.append([model,len(cal.nonzero()[0]),bc,len(gt),sum(alarm),alarm.mean(),means(alarm,gt).mean(),*hit])
  off=np.array([1.,20.,5.])
  for ref in ['previous','current']:
   orig=errors(phase,begin,r,ix[te],ref)
   every=errors(phase+off,begin,r,ix[te],ref)
   # Loop through all 30 independent synthetic interventions with fixed model inputs.
   maxerr=0.
   for label in np.unique(gt):
    use=ix[te][gt==label]
    add=phase.copy();add[r==label]+=off
    chk=errors(add,begin,r,use,ref)-orig[gt==label]
    maxerr=max(maxerr,abs(chk-(off if ref=='previous' else 0.)).max())
   err=abs(every-orig).max();assert max(maxerr,err)<1e-8
   validation.append([labels[k],ref,maxerr,err])
 table('joint',rows,'method calibration_windows calibration_rate windows count pooled segment shift_T shift_N shift_P joint01 speed01 joint02 speed02')
 table('limits',cuts,'method target marginal multiplier bound')
 table('offsets',validation,'method reference one_segment_error shared_offset_error')
if __name__=='__main__':main()

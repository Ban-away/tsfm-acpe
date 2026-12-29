"""Post hoc localization: do not modify any threshold."""
from separate38 import *
from joint38 import shape
def main():
 a,begin,r=arrays();p=a['p'];s=a['i']
 lim=pd.read_csv(D/'limits.csv')
 rows=[];balance=[]
 for corr,base in zip(('plain_three','corrected_three'),('quadratic','vquadratic')):
  b=lim[lim.method==corr].sort_values('target').bound.values
  y=np.load(R/'add0.npz')[base+'_none']
  for j in (1,2):
   ix=np.flatnonzero((s>=49)&(p==j));g=r[ix]
   old,new=[errors(y,begin,r,ix-t,'previous') for t in (1,0)]
   first,second=[errors(y,begin,r,ix-t,'current') for t in (1,0)]
   gap=new-second
   assert np.allclose(gap,old-first) and np.allclose(gap,means(gap,g)[g-g.min()])
   both=shape(old,new)>b;local=shape(first,second)>b;offset=abs(gap)>b
   for i,name in enumerate(('T','N','P','any')):
    pick=lambda q:q[:,i] if i<3 else q.any(1)
    B=pick(both);L=pick(local);O=pick(offset)
    v=means(B,g);drop=(v.sum()-v)/(len(v)-1)
    rows.append([corr,j,name,len(ix),len(v),B.sum(),sum(v>0),sum(v>=.5),v.mean(),means(L,g).mean(),means(O,g).mean(),means(B&~L,g).mean(),means(B&L,g).mean(),drop.min(),drop.max()])
   if corr=='plain_three':
    z=np.c_[a['Z'],a['guide'][:,-30:].mean(1)]
    delta=means(errors(z,begin,r,ix,'previous')-errors(z,begin,r,ix,'current'),g)
    for label,val in zip(('power','inlet','bar','vane','T','N','P'),np.c_[delta,means(gap,g)].T):
     balance.append([j,label,len(val),np.median(abs(val)),np.quantile(abs(val),.9),np.max(abs(val))])
 table('transfer',rows,'method phase target windows groups flagged affected majority previous local boundary lost shared leave_min leave_max')
 table('transition',balance,'phase feature groups median_abs q90_abs max_abs')
if __name__=='__main__':main()

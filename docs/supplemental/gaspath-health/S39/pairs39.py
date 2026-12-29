from cross39 import *
import matched37
def main():
 a=data();m,x=matched37.minute();z=matched37.blocks()
 t=m.index.values.astype('datetime64[s]').astype(int)
 sel=np.searchsorted(t,np.rint(z.day.values*86400).astype(int))[:,None]+np.arange(30)
 assert (m.segment.values[sel]==z.g.values[:,None]).all()
 z['v']=x(487)[sel].mean(1)
 z['late']=(m.index.year.to_numpy()[sel].min(1)>=2024).astype(int)
 # Both endpoints late iff their sum is two. Use separate endpoint indicator by group below.
 left_ok=set(z.g[z.late==1]);right_ok=set(z.g[z.late==0])
 assert not left_ok&right_ok
 c=z[['power','inlet','bar']].values/[1000,10,1]-[5,2.5,100]
 d={'Zc':c,'base':np.column_stack([c]+[c[:,i]*c[:,j] for i in range(3) for j in range(i,3)])}
 z['rawres']=z.N-d['base']@solve(a,a['base'],a['Y'][:,1])[:,0]
 z['condres']=z.N-extra(d,z.v.values)@solve(a,extra(a,a['v']),a['Y'][:,1])[:,0]
 rows=[];counts=[]
 for same,lo,hi,n in [(True,7,14,3396),(False,7,14,2219),(False,30,120,4041)]:
  b=matched37.links(z,1.,same,(lo,hi))
  group=lambda q:q.groupby(['left','right'])
  b=b[group(b)['N'].transform('size')>=5];assert len(b)==n and np.isfinite(b.v).all()
  for scenario,q in [('all',b),('later',b[b.left.isin(left_ok)&b.right.isin(left_ok)])]:
   for name,sub in [('all',q),('band',q[q.N.abs().between(15,25)])]:
    counts.append([int(same),lo,scenario,name,len(sub),group(sub).ngroups])
    if not len(sub):continue
    sgn=np.sign(sub.N)
    rows.append([int(same),lo,scenario,name,len(sub),group(sub).ngroups,group(sub).size().max(),(sub.N*sub.v<0).sum(),sub.N.abs().median(),(sgn*sub.v).median(),sub.rawres.abs().median(),sub.condres.abs().median(),sub['T'].abs().median(),sub.CP.abs().median()])
 write('pair_counts',counts,'same minimum_days period subset pairs groups')
 write('observed',rows,'same minimum_days period subset pairs groups largest opposite speed signed_angle plain corrected T P')
if __name__=='__main__':main()

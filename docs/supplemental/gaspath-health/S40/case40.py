"""Rebuild all valid half hours and the S18 case from minute fields."""
from base40 import *
from matched37 import minute

def main():
 d=data();a=np.load('runs/s21_codex/base.npz');m,x=minute()
 g=d['g'];end=d['end'];t=m.index.values.astype('datetime64[s]').astype(int)
 assert np.array_equal(a['grp'],g)
 w=np.searchsorted(t,end-60)[:,None]+np.arange(-29,1)
 assert (t[w]==end[:,None]+60*np.arange(-30,0)).all()
 assert m.usable.values[w].all() and (m.segment.values[w]==g[:,None]).all()
 assert np.all(np.diff(w.ravel())>0)
 assert np.array_equal(w[:,-1],np.load('runs/sec_v5/base.npz')['q'][a['ids']])
 intake=(x(90)+x(94))/2
 def avg(u):return u[w].mean(1)
 probes=np.column_stack([avg(x(k)) for k in (220,221,222,223,224,227,228,229)])
 Y=np.column_stack([probes.mean(1),avg(x(262)/np.sqrt((intake+273.15)/288.15)),1000*avg(x(60))])
 Z=np.column_stack([avg(x(155)),avg(intake),avg(x(66))])
 err=np.max(abs(np.column_stack([Y-d['Y'],Z-d['Z']])),0)
 assert err.max()<1.e-8
 a1,b1,c1=(Z/[1000.,10.,1.]-[5.,2.5,100.]).T
 X=np.stack([a1,b1,c1,a1*a1,a1*b1,a1*c1,b1*b1,b1*c1,c1*c1],axis=1)
 # Compute normal equations directly, centering within each of the 28 early segments.
 H=np.zeros((9,9));J=np.zeros((9,3))
 for i in range(28):
  z=d['rank']==i;v=X[z]-X[z].mean(0);y=Y[z]-Y[z].mean(0)
  H+=v.T@v/len(y);J+=v.T@y/len(y)
 C=Y-X@np.linalg.solve(H,J);mx=abs(C-d['c']).max();assert mx<1.e-7
 L=d['limits'];j=int(np.unique(d['rank'][a['case']]).item());u=d['first'][j];v=d['last'][j]
 k=int(np.load('runs/s18_codex/focused_seconds.npz')['anchor'])
 assert t[w[u,0]]<t[k]<t[w[u+47,-1]] and (a['case']==(d['rank']==j)).all()
 h=np.arange(u,u+48);le=h[w[h,-1]<k];ri=h[w[h,0]>=k]
 assert len(h)-len(ri)-len(le)==1
 old=C[u-48:u].mean(0);tests=C[u+48:v]
 rows=[]
 for tag,ix in [('previous',np.arange(u-48,u)),('first6',h[:12]),('last6',h[-12:]),('day',h),('before',le),('after',ri)]:
  b=C[ix].mean(0);z=signs(tests-b,L);q=z[:,[0,2]]
  rows.append([tag,len(ix),*(b-old),*np.median(tests-b,0),len(q),*(q!=0).sum(0),sum((q!=0).any(1)),sum((q<0).all(1))])
 table('focus',rows,'ref blocks gap_T gap_N gap_P median_T median_N median_P eligible temperature pressure either both_down')
 V=np.column_stack([Y,avg(x(262)),Z[:,0],avg(x(487)),probes])
 diff=V[ri].mean(0)-V[le].mean(0)
 table('check',[[len(g),*err,mx,len(le),len(ri),48-len(le)-len(ri),*diff[:6],sum(diff[6:]<0),*list(C[ri].mean(0)-C[le].mean(0))]],'blocks err_T err_N err_P err_load err_inlet err_proxy max_fit before after mixed mean_T corrected_N pressure shaft power guide probes_down fitted_T fitted_N fitted_P')
 # Separate loop over all endpoints. No call to the vectorised monitor.
 rows=[]
 for phase in (1,2):
  n=h1=h2=both=first=joint=active=groups=runs=held=0;gap=[]
  for j in np.where(d['p'][d['first']]==phase)[0]:
   u=d['first'][j];v=d['last'][j]
   gap.append((end[u]-1800-end[u-1])/3600)
   A=C[u-48:u].mean(0);B=C[u:u+48].mean(0);prior=False;count=0
   for i in range(u+49,v):
    n+=1;long=short=same=False
    for ch in (0,2):
     for sign in (-1.,1.):
      X0=sign*C[i-1:i+1,ch].min() if sign==1 else -C[i-1:i+1,ch].max()
      flag=X0>sign*A[ch]+L[ch]
      long|=flag;short|=X0>sign*B[ch]+L[ch];same|=flag and sign*(B[ch]-A[ch])>L[ch]
    h1+=int(long);h2+=int(short);both+=int(long and short);first+=int(same)
    joint+=int(short and a['case'][i]);runs+=int(long and not prior);prior=long;count+=int(long)
   active+=int(count>0);groups+=1;held+=count/(v-u-49)
  rows.append([phase,n,groups,h1,h2,both,first,joint,active,runs,held/groups,min(gap),np.median(gap),max(gap)])
 table('audit',rows,'phase positions groups previous local overlap boundary focus affected runs equal gap_min_h gap_med_h gap_max_h')
if __name__=='__main__':main()

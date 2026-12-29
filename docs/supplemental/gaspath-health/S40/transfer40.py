"""Paired sensitivity probes. The old reference is never changed by a current shift."""
from base40 import *
def main():
 d=data();f=d['first'];last=d['last'];C=d['c'][:,[0,2]];L=d['limits'][[0,2]]
 case=np.load('runs/s21_codex/base.npz')['case']
 rows=[];inj=[]
 for phase in (1,2):
  ids=np.flatnonzero(d['p'][f]==phase)
  for m in (6,12,24):
   v=[]
   for j in ids:
    u=f[j];x=C[u+48:last[j]];a=C[u-48:u];b=C[u:u+48]
    chk=lambda r:np.abs(r[-m:].mean(0)-r[:m].mean(0))>L
    q=chk(b);p=chk(a);gap=abs(b.mean(0)-a.mean(0))>L
    check=lambda ref:((signs(x-ref,L)!=0).any(1)).sum()
    v.append([len(x)-1,int(p.any()),int(q.any()),*q.astype(int),int(gap.any()),int(q.any()&gap.any()),int(case[u] and q.any()),(len(x)-1)*int(q.any()),check(a.mean(0))*int(p.any()),check(b.mean(0))*int(q.any()),check(b[:m].mean(0)),check(b[-m:].mean(0))])
   rows.append([phase,m//2,len(ids),*np.sum(v,0)])
  for ch,name in enumerate(['temperature','pressure']):
   l=L[ch]
   for scale,delta in [('two',2.),('large',1.5*l)]:
    for k in [0,24]:
     v=[]
     for j in ids:
      u=f[j];y=C[u:last[j],ch];A=C[u-48:u,ch].mean()
      def read(x):
       r=x[:48];B=r.mean();z=x[48:]-B
       return np.array([B-A,r[-12:].mean()-r[:12].mean()]),z,signs(z,l),signs(x[48:]-A,l)
      base,ref,local,old=read(y)
      for sign in [1,-1]:
       z=y.copy();z[k:]+=delta*sign
       b,r,t,p=read(z)
       retained=(b-base)/(delta*sign);ratio=(r-ref)/(delta*sign)
       assert np.allclose(retained,[1-k/48,k/24]) and np.allclose(ratio,k/48)
       assert np.allclose(z[48:]-y[48:],delta*sign)
       change=(sign*b>l)&(abs(base)<=l)
       v.append([*retained,ratio.mean(),*change.astype(int),((local==0)&(t==sign)).mean(),((old==0)&(p==sign)).mean()])
     inj.append([phase,name,scale,k//2,delta,len(v),*np.mean(v,axis=0)])
 table('admission',rows,'phase hours groups positions prev_change head_change head_T head_P gap both case_head_change affected_positions previous_confirm_on_prev_change local_confirm_on_head_change start_confirm end_confirm')
 table('shift',inj,'phase measure size onset_h amount trials gap_retained first_day_retained local_retained gap_added first_day_added local_added previous_added')
if __name__=='__main__':main()

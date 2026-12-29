"""Independent weighted order statistics, sample interval checks and algebraic replay."""
from score46 import *
def main():
 guard=lock('audit')
 d=data();g=d['g'];p=d['p'];cal=p==1
 t=d['t'];o=np.load(R/'offset.npz')
 assert ((t+800)%1800==0).all() and ((o['t']+800)%1800==900).all()
 assert np.diff(np.sort(np.r_[t,o['t']])).min()>=800
 assert not set(g[p<=1]) & set(o['g']) and not set(g[cal])&set(g[p==0])
 assert t[p==0].max()+800<=t[cal].min() and t[cal].max()+800<=min(o['t'].min(),t[p>=2].min())
 _,ix,n=np.unique(g[cal],return_inverse=True,return_counts=True)
 def q(x):
  u=np.argsort(x,kind='stable')
  W=np.cumsum(1/n[ix[u]])/len(n)
  return x[u[np.searchsorted(W,.99)]]
 check=[];exact={}
 table=pd.read_csv(D/'limits.csv')
 marks=np.load(R/'marked.npz')
 for stage,key,r in loadres(d):
  for mode in ('mean','end'):
   if mode=='mean':
    e=r.mean(1)
   else:e=np.where(r[:,-1]*r[:,-2]>0,np.sign(r[:,-1])*np.minimum(abs(r[:,-1]),abs(r[:,-2])),0.)
   L=np.array([q(np.abs(j)) for j in e[cal].T]);B=q((abs(e[cal])/L).max(1))
   old=table.query("regime==@stage and method==@key and rule==@mode").iloc[0]
   delta=abs(np.r_[L,B]-old[['N','P','T','joint']].to_numpy(float)).max()
   assert delta<1.e-7,(key,mode,delta)
   err=0.
   if mode=='mean':
    if stage!='three':exact[key]=np.r_[L,B]
    f=(abs(e)/L>B).any(1)
    M=[f]
    for series in [np.ones(480),np.arange(1,481)/480]:
     h=series.reshape(30,16).mean(1)[None,:,None]*amp
     A=[(((s*r+h).mean(1)/L)>B)&(~f[:,None]) for s in [-1,1]]
     M.append(np.mean(A,0))
    err=abs(marks[stage+'_'+key][:,4:]-np.column_stack(M)).max()
    assert err==0
   check.append([stage,key,mode,len(r),delta,err])
 save('exact',**exact)
 write('audit',check,'regime method rule windows limit_error mean_disagreement')
 print('checks',len(check))
if __name__=='__main__':main()

"""Paired absolute-level estimates and two-sided controlled measurement tests."""
from score29 import *
def result(e,q,g):
 clean=abs(e)<=q
 x=np.column_stack([clean&(sg*e+2>q) for sg in (-1,1)])
 return by(np.column_stack([abs(e),~clean,x.mean(1),x.all(1)]),g)
def matched1(e,g,rate):
 q=quantile(abs(e),g,1-rate)
 a=result(e,q,g);b=result(e,np.nextafter(q,-np.inf),g)
 lo,hi=a[:,1].mean(),b[:,1].mean()
 assert lo<=rate+1.e-10 and hi>=rate-1.e-10
 u=(rate-lo)/max(1.e-15,hi-lo)
 return a*(1-u)+b*u
def main():
 lock=guard('paired')
 a=dict(np.load(R/'pair_index.npz'));g,f,h=[a[k] for k in ('g','f','h')]
 tr=f==0;c=f==1;i=f==2
 meta=dict(np.load(R/'pair_jobs.npz'));b=np.load(R/'base0.npz')
 assert np.array_equal(b['t'][meta['j']],meta['t'][meta['i']])
 plain=np.mean([np.load(R/f'plain0_{k}.npz')['mu'][:,1].astype(float) for k in seeds],axis=0)
 saved=np.column_stack([b['linear'][:,1],b['ref'][:,1],plain])
 p=np.full((2*len(g),3),np.nan);p[meta['i']]=saved[meta['j']]
 for k in (0,1):
  z=np.load(R/f'pairs{k}.npz');assert np.array_equal(z['ids'],meta['new'][k::2])
  p[z['ids']]=z['values']
 assert np.isfinite(p).all()
 w=np.load(R/'pair_samples.npy',mmap_mode='r')
 features=[]
 for j in range(0,len(w),1024):
  v=w[j:j+1024,:64]
  x,y=signals(v);d=center(np.concatenate([y[:,:,:1],x[:,:,1:]],2))
  z=d.reshape(len(d),4,16,3).mean(2).reshape(len(d),12)
  features.append(z)
 def diff(t):return t[1::2]-t[0::2]
 d=diff(np.concatenate(features))
 l,base,pl=diff(p).T
 X=h[:,:12];Y=h[:,12]
 physical=np.column_stack([l,d])
 designs={'linear':X,'thermal':np.column_stack([X,l]),'past':np.column_stack([X,-d[:,0]]),
  'chronos':np.column_stack([X,base]),'all3':np.column_stack([X,l,-d[:,0],base]),
  'history':np.column_stack([X,physical]),'history_c2':np.column_stack([X,physical,base]),
  'history_plain':np.column_stack([X,physical,pl])}
 tab=[];comp=[];main={};test=[];strata=[]
 ref=pd.read_csv(D/'anchor.csv').query("method=='adjust' and amp==2").iloc[0]
 for name,u in designs.items():
  wt=counts(g[tr]);sd=np.sqrt(wt@(u[tr]**2)).clip(1.e-6);v=u/sd
  m=v[tr].T*wt;b=np.linalg.solve(m@v[tr]+.01*np.eye(v.shape[1]),m@Y[tr])/sd
  e=Y-u@b
  reversal=abs(-Y-(-u)@b+e).max()
  offset=abs(Y+2-u@b-e-2).max()
  assert max(reversal,offset)<1.e-8
  q=quantile(abs(e[c]),g[c])
  ca=by(abs(e[c])>q,g[c]).mean()
  assert ca<=.0100001
  v=result(e[i],q,g[i])
  assert np.allclose(v[:,3],by((abs(e[i])<=q)&(abs(e[i])<2-q),g[i]))
  if name=='linear':
   assert np.allclose(v.mean(0),[ref.mae,ref.background,ref.detection,ref.both])
  r=matched1(e[i],g[i],.01);s=matched1(e[i],g[i],.02)
  main[name]=np.column_stack([v,r[:,3],s[:,3]])
  tab.append([name,u.shape[1],sum(i),len(v),q,ca,*v.mean(0),*ci(v[:,3]),r[:,3].mean(),s[:,3].mean(),np.mean(abs(e[i])>q),np.mean(abs(e[i])),reversal,offset])
  cuts=np.array([quantile(abs(e[c&(g!=j)]),g[c&(g!=j)]) for j in np.unique(g[c])])
  vals=np.stack([result(e[i],k,g[i]).mean(0) for k in np.unique(cuts)])
  test.append([name,cuts.min(),cuts.max(),vals[:,1].min(),vals[:,1].max(),vals[:,3].min(),vals[:,3].max()])
  norm=np.linalg.norm(X,axis=1)
  for cond,key in [(norm<.5,'near'),(norm>=.5,'edge')]:
   ix=i&cond
   if ix.any():
    z=result(e[ix],q,g[ix]);strata.append([name,key,ix.sum(),len(z),*z.mean(0)])
 for x,y in [('thermal','linear'),('past','linear'),('chronos','linear'),('all3','linear'),('history','linear'),('history_c2','history'),('history_plain','history'),('history_plain','history_c2')]:
  for j,m in enumerate(['mae','background','detection','both','both_1pct','both_2pct']):
   d=main[x][:,j]-main[y][:,j]
   comp.append([x,y,m,len(d),sum(d<0),d.mean(),*ci(d)])
 write('pairlevel',tab,'method columns points groups threshold calibration mae background detection both low high both_1pct both_2pct pooled_bg pooled_mae exchange_err shift_err')
 write('pairdiff',comp,'method control metric groups negative delta low high')
 write('pairlimits',test,'method cut_min cut_max background_min background_max both_min both_max')
 write('pairdistance',strata,'method region points groups mae background detection both')
 print('COMPLETE paired')
if __name__=='__main__':main()

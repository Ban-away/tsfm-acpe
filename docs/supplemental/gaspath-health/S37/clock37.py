"""Sensitivity to window selection at clock boundaries, under the original S36 fit."""
from matched37 import D,minute,np,pd,Path
from common36 import R,data,weights
from operating36 import design,predict
from alarm36 import limit
def clock(d):
 m,_=minute()
 mt=m.index.to_numpy(dtype='datetime64[m]').astype(int)
 idx=np.flatnonzero(((mt+1)%30==0)&m.usable.values&np.isin(m.segment.values,np.unique(d['g'][d['p']==2])))
 j=idx[:,None]+np.arange(-6,1)
 ok=(np.diff(mt[j],axis=1)==1).all(1)&m.usable.values[j].all(1)&(m.segment.values[j]==m.segment.values[idx,None]).all(1)
 idx=idx[ok];start=(mt[idx]+1)*60-416;g=m.segment.values[idx]
 assert np.all(np.diff(start)>=1800) and np.all((start+416)%1800==0)
 a=np.load('runs/s26_codex/aligned.npz');prior=np.load('runs/s34_codex/sample.npz')
 ix=prior['ix'][prior['p']<3];f=a['f'][ix];t=a['t'][ix]-320
 assert t[f==1].max()+416<=start.min() and not np.isin(g,a['g'][ix][f<2]).any()
 old=np.sort(t[f==2]);i=np.searchsorted(old,start)
 gap=np.minimum(abs(old[i.clip(0,len(old)-1)]-start),abs(old[(i-1).clip(0,len(old)-1)]-start))
 w=np.zeros((len(g),416,4));c=np.zeros((len(g),3));seen=np.zeros(len(g),int);good=np.zeros(len(g),bool)
 for path in sorted(Path('runs/s23_codex/monthly').glob('??????.npy')):
  x=np.load(path,mmap_mode='r')
  pick=np.flatnonzero((start+415>=x[0,0])&(start+415<=x[-1,0]))
  if not len(pick):continue
  # Right-open blocks end at HH:00 or HH:30 and cannot straddle a calendar month.
  t=x[:,0].astype(int)
  for off in range(0,len(pick),128):
   u=pick[off:off+128];b=x[(np.searchsorted(t,start[u])[:,None]+np.arange(416)).clip(0,len(x)-1)]
   good[u]=((b[:,:,0]==start[u,None]+np.arange(416))&np.isfinite(b).all(-1)&(b[:,:,2]>=1200)&(b[:,:,5]>=10000)&(b[:,:,10]>=7000)).all(1)
   seen[u]+=1
   temp=b[:,:,7:9].mean(2)
   w[u]=np.stack([b[:,:,2],b[:,:,5]/np.sqrt((temp+273.15)/288.15),b[:,:,6]*1000,b[:,:,-8:].mean(2)],2)
   c[u]=np.stack([b[:,312:320,2].mean(1),temp[:,312:320].mean(1),b[:,312:320,9].mean(1)],1)
 assert (seen==1).all()
 z=w[good]-w[good,312:320].mean(1,keepdims=True)
 y=z[:,-16:,1:].mean(1);z[:,320:,1:]=0;z=z.astype('f')
 assert np.isfinite(z).all() and np.isfinite(y).all()
 return dict(g=g[good],c=c[good],x=z,y=y,p=np.full(len(z),5),dp=z[:,-8:,0].astype(float).mean(1),span=np.ptp(z[:,312:,0].astype(float),1)),gap[good],len(g)
def main():
 orig=data();new,gap,n=clock(orig)
 o=orig['p']<3;d={k:np.concatenate([orig[k][o],v]) for k,v in new.items()}
 tr=d['p']==0;cal=d['p']==1;later=d['p']==5
 assert len(np.unique(d['g'][later]))==30
 m=design(d)['state'];pred=predict(m,d)
 oldpred=np.load(R/'physical.npz')['state'][o]
 err=abs(oldpred-pred[~later]).max();assert err<1.e-7
 x=d['x'][:,:,0].astype(float)
 peak=np.max(abs(np.diff(x[:,312:].reshape(-1,13,8).mean(2),axis=1)),1)
 z=np.c_[d['span'],abs(x[:,-16:].mean(1)),np.ptp(x[:,:320],axis=1),peak]
 z=np.c_[np.log1p(z/30),d['c'][:,:2]];w=weights(d['g'][tr])
 mu=w@z[tr];sd=np.sqrt(w@((z[tr]-mu)**2))
 b=pd.read_csv('reports/s36_codex/slopes.csv').query("rule=='condition'").sort_values('feature').iloc[:,2:].values
 scale=np.exp((((z-mu)/sd)@b).clip(np.log(.5),np.log(20)))
 oldscale=np.load(R/'scales.npz')['condition'][o]
 serr=abs(scale[~later]-oldscale).max();assert serr<1.e-6
 cut=np.quantile(np.ptp(x[cal],1),.99)
 assert np.array_equal((d['span']>cut)[~later],orig['hi'][o])
 active=d['span'][later]>cut
 res=(d['y']-pred)[later];g=new['g'];rows=[]
 for rule in ('fixed','condition'):
  r=(orig['y'][o]-oldpred)[cal[~later]]
  if rule=='condition':r=r/oldscale[cal[~later]]
  lim,joint=limit(r,d['g'][cal])
  over=(abs(res)/(scale[later] if rule=='condition' else 1)/lim>joint).any(1)
  for k,sel in [('all',gap>=0),('strong',active),('disjoint',gap>=416),('disjoint_strong',(gap>=416)&active)]:
   a=over[sel];by=pd.Series(a).groupby(g[sel]).mean()
   assert len(a)>0
   rows.append([rule,k,n,len(a),len(by),sum(a),a.mean(),by.mean(),err,serr])
 out=pd.DataFrame(rows,columns='rule subset candidate windows groups alarms pooled segment prediction_error scale_error'.split())
 out.to_csv(D/'clock.csv',index=False,float_format='%.12g')
 print(out.to_string(index=False))
if __name__=='__main__':main()
